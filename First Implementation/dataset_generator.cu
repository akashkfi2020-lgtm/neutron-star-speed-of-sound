/*
 * ns_eos_dataset.cu -- neutron-star EoS ensemble, TOV integration and ML dataset on one NVIDIA GPU
 *
 * Method:  S. Chatterjee, H. Sudhakaran, R. Mallick, Eur. Phys. J. C 84, 1291 (2024)   ["CSM"]
 * Tables:  K. Hebeler, J. M. Lattimer, C. J. Pethick, A. Schwenk, ApJ 773, 11 (2013)   ["HLPS"]
 *
 * INPUT FILES: none required. These tables are compiled in (copied from the two papers):
 *   BPS crust        HLPS Table 7, 78 rows (the one row at the BPS / Negele-Vautherin join where
 *                    P decreases is dropped automatically)
 *   CET soft/stiff   HLPS Table 5, rows n/n0 = 0.5792 ... 1.1
 *   18 pulsar M-R    CSM Table 1
 * Optional overrides (CSV, lines starting with '#' are comments):
 *   --bps F, --cet-soft F, --cet-stiff F   rows "eps,P"            (MeV/fm^3)
 *   --pulsars F                            rows "name,M,dM,R,dR"   (Msun, km)
 *
 * LIBRARIES: CUDA Toolkit 12.x or 13.x (runtime + cuRAND device headers) and C++17. Recent Visual
 *   Studio 2022 updates require CUDA 12.4 or newer. (Compile-tested with nvcc 12.6 and 13.3 on
 *   Linux/g++; not yet with MSVC.)
 *
 * BUILD
 *   Windows, "x64 Native Tools Command Prompt for VS 2022":
 *     nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "/O2 /EHsc" ns_eos_dataset.cu -o ns_eos_dataset.exe
 *   Linux:
 *     nvcc -O3 -std=c++17 -arch=sm_86 ns_eos_dataset.cu -o ns_eos_dataset
 *
 * RUN
 *   ns_eos_dataset [--seed N] [--candidates 40000] [--obs 100] [--rows-per-file 1000000] [--out DIR]
 *
 * OUTPUT (in --out, default: current directory)
 *   neutron_star_dataset.csv        M1,R1,...,M15,R15,cs2_1..cs2_6   (36 columns; Msun, km, c = 1)
 *   sampled_energy_densities.csv    row_id,eos_id,obs_id,eps_1..eps_6  (same row order as above)
 *   accepted_mr_sequences.csv       eos_id,eps_c,M,R
 *   accepted_eos_knots.csv          the knot values that define each accepted EoS
 *   eos_status.csv                  every candidate: CET branch, outcome, M_TOV
 *   eos_acceptance_summary.csv      counts, rejection %, failures, seed
 *   Excel stops at 1,048,576 rows per sheet, so longer files are written as *_part01.csv, ...
 *
 * EXPECTED SIZE
 *   In a 40,000-candidate test of this source (CPU emulation), 79 % passed M_TOV >= 2 Msun, so
 *   expect about 3.2 million rows and 1.5 GB of output. (CSM do not report a rejection rate; their
 *   20,000 EoSs are a training split of the 40,000.)
 *
 * MAIN NUMERICAL PARAMETERS: section 2.
 *
 * WHAT CSM SPECIFY
 *   BPS up to 0.57 n0; soft or stiff CET up to 1.1 n0; cs2 randomised in [0,1] on six equal
 *   segments of [eps0, 10 eps0] with linear interpolation, then at 25, 55, 90 eps0 with cs2 -> 1/3;
 *   40,000 EoSs; keep M_TOV >= 2 Msun; 15 M-R points, each shifted within the error of a pulsar
 *   whose mass window contains it; training masses above 0.5 Msun.
 *
 * CHOICES MADE HERE (NOT IN CSM)
 *   - cs2 ~ U(0,1), with a floor of 1e-6 so that P(eps) stays invertible.
 *   - soft or stiff CET chosen by a fair coin for each EoS.
 *   - cs2(90 eps0) = 1/3 exactly. The 55-90 eps0 segment is a cubic smoothstep, so cs2 arrives at
 *     1/3 with zero slope.
 *   - Overlap eps0 .. eps(1.1 n0): quadratic P(eps). Matching P and cs2 at BOTH ends is four
 *     conditions on three coefficients. P(eps0), cs2(eps0) and P(1.1 n0) are imposed, and the
 *     random region starts from the quadratic's own end slope. P and cs2 stay continuous; only the
 *     table's slope at 1.1 n0 is not imposed (the mismatch is printed at run time).
 *   - Tables, including the gap between BPS (0.5 n0) and CET (0.5792 n0), use monotone cubic
 *     (Fritsch-Carlson) interpolation of ln P against ln eps.
 *   - M-R points are uniform in mass on the stable branch, limited to masses inside at least one
 *     pulsar window. Noise is uniform within +-1 sigma. Pairs are sorted by the noisy mass.
 *   - The six target eps are U(0, 10 eps0), drawn independently for every row.
 *     TRAINING NOTE: these eps are not among the 30 inputs, so no model can tell the six outputs
 *     apart; on the test run at most about 11 % of the target variance was explainable. Either
 *     add eps_1..eps_6 (sampled_energy_densities.csv) to the inputs, or predict the knot values
 *     in accepted_eos_knots.csv (what CSM do). Split train/test by eos_id, not by row.
 *   - CSM quote both 50 and 100 repetitions per EoS; the default here is 100.
 *
 * RANDOM NUMBERS: cuRAND Philox4x32-10. EoS i uses subsequence i of key "seed"; dataset row
 *   (i, obs) uses subsequence i*obsPerEos+obs of a second key. Results do not depend on batch size.
 */

#define _CRT_SECURE_NO_WARNINGS
#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// =============================================================================
// 1. PHYSICAL CONSTANTS AND UNIT CONVERSIONS
//    eps and P stay in MeV/fm^3 everywhere. TOV uses G = c = 1 with radius in km and
//    mass in Msun, so only two conversion factors are needed:
//      KAPPA [km^-2 per MeV/fm^3] = (G/c^4) * (1 MeV/fm^3 in J/m^3) * (m^2 per km^2)
//      LSUN  [km per Msun]        = G*Msun/c^2
// =============================================================================
constexpr double PI        = 3.14159265358979323846;
constexpr double G_SI      = 6.67430e-11;        // m^3 kg^-1 s^-2 (CODATA 2018)
constexpr double C_SI      = 299792458.0;        // m s^-1
constexpr double GMSUN_SI  = 1.32712440018e20;   // m^3 s^-2
constexpr double MEVFM3_SI = 1.602176634e32;     // J m^-3 per MeV fm^-3
constexpr double KAPPA     = G_SI / (C_SI * C_SI * C_SI * C_SI) * MEVFM3_SI * 1.0e6;  // ~1.3238e-6
constexpr double LSUN      = GMSUN_SI / (C_SI * C_SI) * 1.0e-3;                       // ~1.4766
constexpr double EPS0      = 148.0;              // saturation energy density, MeV/fm^3 (n0 = 0.16 fm^-3)

// =============================================================================
// 2. NUMERICAL PARAMETERS
// =============================================================================
constexpr int    N_KNOTS   = 10;                 // eps(1.1n0), 2.5..10 eps0 (six), 25, 55, 90 eps0
constexpr int    N_CENTRAL = 96;                 // central densities per EoS, log spaced
constexpr double EPSC_MIN  = 0.7 * EPS0;
constexpr double EPSC_MAX  = 15.0 * EPS0;         // raising to 90 eps0 changed no accept/reject decision
constexpr int    N_HI      = 1024;               // (eps,P,h) nodes per EoS on [eps0, EPSC_MAX]
constexpr int    MAX_NODES = 192;                // input rows: crust + CET
constexpr int    SUBDIV    = 16;                 // low-density table points per input interval
constexpr int    MAX_LOW   = MAX_NODES * SUBDIV + 2;
constexpr int    N_PAIRS   = 15;                 // M-R pairs per row
constexpr int    N_TARGETS = 6;                  // cs2 values per row
constexpr double CS2_FLOOR = 1.0e-6;
constexpr double M_ACCEPT  = 2.0;                // Msun
constexpr double M_SAMPLE_MIN = 0.5;             // Msun
// TOV: adaptive Runge-Kutta-Fehlberg 4(5) (Kreyszig, Sec. 21.1); lengths in km
constexpr double TOV_R0 = 1.0e-4;                // start radius (series solution inside)
constexpr double TOV_DR0 = 1.0e-3, TOV_DR_MIN = 1.0e-6, TOV_DR_MAX = 0.5;
constexpr double TOV_RTOL = 1.0e-7, TOV_ATOL = 1.0e-10;   // local error per step
constexpr double TOV_H_SURFACE = 1.0e-9;         // surface reached when pseudo-enthalpy h <= this
constexpr int    TOV_MAX_STEPS = 10000;          // accepted + rejected
// GPU execution
constexpr int    BLOCK = 128;
constexpr int    EOS_BATCH = 2048;               // candidates resident on the GPU at once
constexpr int    ROW_CHUNK = 100000;             // dataset rows per kernel launch
constexpr double KERNEL_SECONDS = 0.2;           // TOV launch target; Windows kills kernels near 2 s

enum : int { ST_ACCEPTED = 0, ST_LOW_MASS = 1, ST_TOV_FAILED = 2, ST_BAD_EOS = 3 };
enum : int { TOV_OK = 0, TOV_STEPS = 1, TOV_NAN = 2, TOV_HORIZON = 3, TOV_SKIPPED = 4 };

// =============================================================================
// 3. DATA STRUCTURES
// =============================================================================
struct Branch {                       // one CET branch (0 soft, 1 stiff), shared by all its EoSs
    int n, nLow, ok;
    double x[MAX_NODES], y[MAX_NODES], d[MAX_NODES];  // ln eps, ln P, dlnP/dlneps (host sends eps, P)
    double epsA, pA, sA;                              // eps0: P and cs2 from the table
    double epsB, pB, sB, sBtable;                     // eps(1.1 n0); sB = quadratic's end slope
    double lowEps[MAX_LOW], lowP[MAX_LOW], lowH[MAX_LOW];  // TOV table: vacuum .. eps0
};
struct EosParams { double cs2[N_KNOTS], p[N_KNOTS]; int branch, valid; };
struct Summary   { double mtov, epsAtMax; int status, failedStars, atGridEdge; };
struct Pulsar    { double M, dM, R, dR; };
struct Point     { double eps, P; };

// =============================================================================
// 4. INPUT TABLES
// =============================================================================
static const Point BPS_TABLE[] = {   // {eps, P}, HLPS Table 7
    {4.385e-12, 6.303e-25}, {4.407e-12, 6.303e-24}, {4.547e-12, 6.303e-23},
    {6.472e-12, 7.551e-22}, {9.150e-12, 8.737e-21}, {2.516e-11, 1.061e-19},
    {1.183e-10, 3.632e-18}, {6.416e-10, 1.186e-16}, {5.825e-9, 6.081e-15},
    {1.463e-8, 3.100e-14}, {3.675e-8, 1.517e-13}, {9.228e-8, 7.183e-13},
    {2.319e-7, 3.286e-12}, {5.825e-7, 1.447e-11}, {1.463e-6, 6.088e-11},
    {3.676e-6, 2.441e-10}, {4.627e-6, 3.282e-10}, {9.233e-6, 8.955e-10},
    {1.842e-5, 2.392e-9}, {3.676e-5, 6.278e-9}, {7.337e-5, 1.625e-8},
    {1.464e-4, 4.166e-8}, {1.843e-4, 5.453e-8}, {2.922e-4, 1.017e-7},
    {4.631e-4, 1.890e-7}, {5.830e-4, 2.577e-7}, {7.342e-4, 3.143e-7},
    {9.245e-4, 4.281e-7}, {1.465e-3, 7.938e-7}, {2.323e-3, 1.470e-6},
    {3.683e-3, 2.722e-6}, {4.637e-3, 3.533e-6}, {5.836e-3, 4.807e-6},
    {7.353e-3, 6.540e-6}, {9.256e-3, 8.893e-6}, {1.166e-2, 1.209e-5},
    {1.468e-2, 1.562e-5}, {1.848e-2, 2.124e-5}, {2.328e-2, 2.888e-5},
    {2.931e-2, 3.713e-5}, {3.692e-2, 5.048e-5}, {4.649e-2, 6.865e-5},
    {5.852e-2, 9.330e-5}, {7.376e-2, 1.269e-4}, {9.284e-2, 1.621e-4},
    {1.029e-1, 1.805e-4}, {1.169e-1, 2.053e-4}, {1.473e-1, 2.791e-4},
    {1.855e-1, 3.630e-4}, {2.398e-1, 4.871e-4}, {2.488e-1, 4.924e-4},
    {2.917e-1, 5.212e-4}, {3.688e-1, 5.678e-4}, {4.443e-1, 6.135e-4},
    {5.427e-1, 6.759e-4}, {6.673e-1, 7.601e-4}, {8.207e-1, 8.731e-4},
    {9.390e-1, 5.944e-4}, {3.762, 5.799e-3}, {7.530, 1.166e-2},
    {11.30, 2.085e-2}, {15.08, 3.216e-2}, {18.86, 4.515e-2},
    {22.64, 5.961e-2}, {26.42, 7.544e-2}, {30.21, 9.260e-2},
    {34.00, 1.110e-1}, {37.79, 1.308e-1}, {41.58, 1.518e-1},
    {45.38, 1.742e-1}, {49.18, 1.980e-1}, {52.98, 2.231e-1},
    {56.78, 2.497e-1}, {60.58, 2.777e-1}, {64.38, 3.073e-1},
    {68.19, 3.385e-1}, {72.00, 3.713e-1}, {75.81, 4.054e-1},
};
static const Point CET_SOFT[] = {    // {eps, P}, HLPS Table 5, n/n0 = 0.5792 ... 1.1
    {87.90, 0.4470}, {108.2, 0.7162}, {119.5, 0.9094}, {131.5, 1.154},
    {144.4, 1.464},  {158.0, 1.851},  {167.8, 2.163}
};
static const Point CET_STIFF[] = {
    {87.99, 0.6960}, {108.4, 1.150},  {119.7, 1.473},  {131.9, 1.880},
    {144.8, 2.392},  {158.7, 3.028},  {168.5, 3.542}
};
static const Pulsar PULSARS[] = {    // {M, dM, R, dR}, CSM Table 1
    {1.42, 0.49, 11.71, 2.48},  // M13
    {1.08, 0.30,  8.89, 1.16},  // M28
    {1.44, 0.48, 12.04, 2.30},  // M30
    {1.41, 0.54, 11.75, 3.47},  // NGC 6304
    {1.25, 0.39, 11.48, 1.73},  // NGC 6397
    {1.23, 0.38,  9.80, 1.76},  // omega Cen
    {1.60, 0.31, 10.36, 1.98},  // 4U 1608-52
    {1.79, 0.26, 11.47, 1.53},  // 4U 1724-20
    {1.76, 0.26, 11.31, 1.75},  // 4U 1820-30
    {1.59, 0.24, 10.40, 1.56},  // EXO 1745-24
    {1.59, 0.37, 10.44, 2.17},  // KS 1731-26
    {1.70, 0.30, 11.25, 1.78},  // SAX J1748.9-2021
    {1.18, 0.37, 10.05, 1.16},  // X5
    {1.37, 0.37, 10.87, 1.24},  // X7
    {1.90, 0.30, 12.40, 0.40},  // 4U 1702-42
    {1.44, 0.07, 13.60, 0.85},  // PSR J0437-4715
    {1.44, 0.15, 13.02, 1.15},  // PSR J0030+0451
    {2.08, 0.07, 13.70, 2.05}   // PSR J0740+6620
};

// Numeric CSV rows; blank and '#' lines are skipped, the first skipCols fields (names) are ignored.
static std::vector<std::vector<double>> readCsv(const std::string& path, int skipCols, int nCols) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<std::vector<double>> rows;
    std::string line;
    for (int lineNo = 1; std::getline(in, line); ++lineNo) {
        if (line.empty() || line[0] == '#' || line == "\r") continue;
        std::stringstream ss(line);
        std::string field;
        std::vector<double> v;
        for (int col = 0; std::getline(ss, field, ','); ++col) {
            if (col < skipCols) continue;
            try { v.push_back(std::stod(field)); }
            catch (const std::exception&) {
                throw std::runtime_error(path + ": bad number on line " + std::to_string(lineNo));
            }
        }
        if (static_cast<int>(v.size()) != nCols)
            throw std::runtime_error(path + ": wrong number of columns on line " + std::to_string(lineNo));
        rows.push_back(v);
    }
    if (rows.empty()) throw std::runtime_error(path + ": no data rows");
    return rows;
}

template <size_t N>
static std::vector<Point> loadEosTable(const std::string& path, const Point (&builtin)[N]) {
    if (path.empty()) return std::vector<Point>(builtin, builtin + N);
    std::vector<Point> t;
    for (const auto& r : readCsv(path, 0, 2)) t.push_back({r[0], r[1]});
    return t;
}

// Crust rows below the CET band, then the CET rows. Rows that break monotonicity are dropped.
static std::vector<Point> joinTables(const std::vector<Point>& crust, const std::vector<Point>& cet,
                                     const char* name) {
    std::vector<Point> t;
    for (const Point& p : crust) {
        if (p.eps >= cet.front().eps || p.P >= cet.front().P) continue;
        if (!(p.eps > 0.0 && p.P > 0.0)) throw std::runtime_error("EoS tables need eps > 0 and P > 0");
        if (!t.empty() && (p.eps <= t.back().eps || p.P <= t.back().P)) {
            std::printf("  [%s] dropped non-monotonic crust row eps=%.4g P=%.4g\n", name, p.eps, p.P);
            continue;
        }
        t.push_back(p);
    }
    for (const Point& p : cet) {
        if (!t.empty() && (p.eps <= t.back().eps || p.P <= t.back().P))
            throw std::runtime_error("CET table is not strictly increasing");
        t.push_back(p);
    }
    if (t.size() < 4 || t.size() > MAX_NODES) throw std::runtime_error("EoS table size out of range");
    if (!(cet.front().eps < EPS0 && cet.back().eps > EPS0 && cet.back().eps < 2.5 * EPS0))
        throw std::runtime_error("CET table must bracket eps0 and end below 2.5 eps0");
    return t;
}

// =============================================================================
// 5. INTERPOLATION AND EoS EVALUATION (BPS + CET, quadratic overlap, random region)
// =============================================================================
__host__ __device__ inline bool notFinite(double v) { return !(fabs(v) <= 1.0e300); }

__host__ __device__ inline double knotEps(const Branch& b, int k) {
    if (k == 0) return b.epsB;
    if (k <= 6) return EPS0 * (1.0 + 1.5 * k);          // six equal segments of [eps0, 10 eps0]
    return EPS0 * (k == 7 ? 25.0 : (k == 8 ? 55.0 : 90.0));
}
__host__ __device__ inline double centralEps(int k) {
    return EPSC_MIN * exp(log(EPSC_MAX / EPSC_MIN) * k / (N_CENTRAL - 1));
}

// Monotone cubic Hermite interpolation of ln P against ln eps; cs2 is its analytic derivative.
__host__ __device__ inline void tableEval(const Branch& b, double eps, double& P, double& cs2) {
    const double x = eps > 0.0 ? log(eps) : -1.0e300;
    if (x < b.x[0] - 1.0e-9) { P = 0.0; cs2 = 0.0; return; }        // vacuum below the first row
    int lo = 0, hi = b.n - 1;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (b.x[mid] <= x) lo = mid; else hi = mid; }
    const double w = b.x[lo + 1] - b.x[lo], t = (x - b.x[lo]) / w, t2 = t * t, t3 = t2 * t;
    const double y = (2 * t3 - 3 * t2 + 1) * b.y[lo] + (t3 - 2 * t2 + t) * w * b.d[lo]
                   + (-2 * t3 + 3 * t2) * b.y[lo + 1] + (t3 - t2) * w * b.d[lo + 1];
    const double dy = (6 * t2 - 6 * t) * (b.y[lo] - b.y[lo + 1]) / w
                    + (3 * t2 - 4 * t + 1) * b.d[lo] + (3 * t2 - 2 * t) * b.d[lo + 1];
    P = exp(y);
    cs2 = P / eps * dy;
}

// P(eps) and cs2(eps) of a complete EoS on 0 <= eps <= 90 eps0.
__host__ __device__ inline void eosEval(const Branch& b, const EosParams& e, double eps,
                                        double& P, double& cs2) {
    if (eps < b.epsA) { tableEval(b, eps, P, cs2); return; }          // BPS + CET
    if (eps <= b.epsB) {                                              // quadratic overlap
        const double u = eps - b.epsA, c = 0.5 * (b.sB - b.sA) / (b.epsB - b.epsA);
        P = b.pA + u * (b.sA + c * u);
        cs2 = b.sA + 2.0 * c * u;
        return;
    }
    int k = 0;                                                        // random region
    while (k < N_KNOTS - 2 && eps > knotEps(b, k + 1)) ++k;
    const double x0 = knotEps(b, k), w = knotEps(b, k + 1) - x0;
    const double t = fmin((eps - x0) / w, 1.0);
    const double a = e.cs2[k], jump = e.cs2[k + 1] - a;
    // P is the exact integral of cs2, so it is continuous by construction.
    if (k == N_KNOTS - 2) {                                           // smooth approach to 1/3
        cs2 = a + jump * t * t * (3.0 - 2.0 * t);
        P = e.p[k] + w * (a * t + jump * (t * t * t - 0.5 * t * t * t * t));
    } else {                                                          // linear cs2
        cs2 = a + jump * t;
        P = e.p[k] + w * t * (a + 0.5 * jump * t);
    }
}

// =============================================================================
// 6. EoS CONSTRUCTION KERNELS
// =============================================================================
__host__ __device__ inline double endSlope(double h0, double h1, double m0, double m1) {
    double d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);           // shape-preserving 3-point
    if (d * m0 <= 0) d = 0;
    else if (m0 * m1 <= 0 && fabs(d) > 3 * fabs(m0)) d = 3 * m0;
    return d;
}

// TOV table of one branch from vacuum up to epsEnd.
__device__ inline void buildLowTable(Branch& b, double epsEnd) {
    const int n = b.n;
    // Pseudo-enthalpy h = int dP/(eps+P), Simpson's rule in ln eps; h = 0 at the first row.
    auto integrand = [&](double x) {
        const double e = exp(x);
        double p, c;
        tableEval(b, e, p, c);
        return e * c / (e + p);
    };
    const double xEnd = log(epsEnd);
    double h = 0.0, s;
    int m = 1;
    b.lowEps[0] = exp(b.x[0]); b.lowP[0] = exp(b.y[0]); b.lowH[0] = 0.0;
    for (int i = 0; i < n - 1 && b.x[i] < xEnd; ++i) {
        const double dx = (fmin(b.x[i + 1], xEnd) - b.x[i]) / SUBDIV;
        for (int j = 0; j < SUBDIV; ++j, ++m) {
            const double xa = b.x[i] + j * dx;
            h += dx / 6.0 * (integrand(xa) + 4.0 * integrand(xa + 0.5 * dx) + integrand(xa + dx));
            b.lowEps[m] = exp(xa + dx);
            tableEval(b, b.lowEps[m], b.lowP[m], s);
            b.lowH[m] = h;
            if (!(b.lowP[m] > b.lowP[m - 1] && b.lowH[m] > b.lowH[m - 1] && s <= 1.0)) b.ok = 0;
        }
    }
    b.lowEps[m - 1] = epsEnd;
    tableEval(b, epsEnd, b.lowP[m - 1], s);
    b.nLow = m;
}

// One thread per CET branch: spline slopes, overlap data and the low-density TOV table.
__global__ void prepareBranchKernel(Branch* br) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 2) return;
    Branch& b = br[id];
    const int n = b.n;
    for (int i = 0; i < n; ++i) { b.x[i] = log(b.x[i]); b.y[i] = log(b.y[i]); }
    for (int k = 1; k < n - 1; ++k) {                                 // Fritsch-Carlson slopes
        const double h0 = b.x[k] - b.x[k - 1], h1 = b.x[k + 1] - b.x[k];
        const double m0 = (b.y[k] - b.y[k - 1]) / h0, m1 = (b.y[k + 1] - b.y[k]) / h1;
        const double w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
        b.d[k] = (m0 * m1 <= 0) ? 0.0 : (w1 + w2) / (w1 / m0 + w2 / m1);
    }
    b.d[0] = endSlope(b.x[1] - b.x[0], b.x[2] - b.x[1],
                      (b.y[1] - b.y[0]) / (b.x[1] - b.x[0]), (b.y[2] - b.y[1]) / (b.x[2] - b.x[1]));
    b.d[n - 1] = endSlope(b.x[n - 1] - b.x[n - 2], b.x[n - 2] - b.x[n - 3],
                          (b.y[n - 1] - b.y[n - 2]) / (b.x[n - 1] - b.x[n - 2]),
                          (b.y[n - 2] - b.y[n - 3]) / (b.x[n - 2] - b.x[n - 3]));

    b.epsA = EPS0;
    b.epsB = exp(b.x[n - 1]);
    tableEval(b, b.epsA, b.pA, b.sA);
    tableEval(b, b.epsB, b.pB, b.sBtable);
    b.sB = 2.0 * (b.pB - b.pA) / (b.epsB - b.epsA) - b.sA;            // quadratic through pA, sA, pB
    b.ok = (b.sA > 0 && b.sA <= 1 && b.sB > 0 && b.sB <= 1) ? 1 : 0;

    buildLowTable(b, b.epsA);
}

// Draw the random sound speeds and integrate dP/deps = cs2 across the knots.
__global__ void generateEosKernel(const Branch* br, EosParams* out, unsigned long long seed,
                                  int firstId, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, static_cast<unsigned long long>(firstId + i), 0ULL, &rng);
    EosParams& e = out[i];
    e.branch = curand_uniform_double(&rng) <= 0.5 ? 0 : 1;
    const Branch& b = br[e.branch];
    e.cs2[0] = b.sB;                                                  // continuity with the overlap
    for (int k = 1; k < N_KNOTS - 1; ++k)
        e.cs2[k] = CS2_FLOOR + (1.0 - CS2_FLOOR) * curand_uniform_double(&rng);
    e.cs2[N_KNOTS - 1] = 1.0 / 3.0;                                   // conformal value at 90 eps0
    e.p[0] = b.pB;
    for (int k = 0; k + 1 < N_KNOTS; ++k)                             // exact for linear/smoothstep
        e.p[k + 1] = e.p[k] + 0.5 * (e.cs2[k] + e.cs2[k + 1]) * (knotEps(b, k + 1) - knotEps(b, k));
    e.valid = b.ok;
    for (int k = 0; k < N_KNOTS; ++k)
        if (!(e.cs2[k] >= 0.0 && e.cs2[k] <= 1.0) || notFinite(e.p[k]) || (k && e.p[k] <= e.p[k - 1]))
            e.valid = 0;
}

// Per-EoS (P,h) table on the shared energy grid eg[] for eps >= eps0; also checks monotonicity.
__global__ void buildTablesKernel(const Branch* br, EosParams* par, const double* eg,
                                  double* Pt, double* Ht, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    EosParams& e = par[i];
    const Branch& b = br[e.branch];
    double* P = Pt + static_cast<size_t>(i) * N_HI;
    double* H = Ht + static_cast<size_t>(i) * N_HI;
    double p, s;
    eosEval(b, e, eg[0], p, s);
    double h = b.lowH[b.nLow - 1], f0 = s / (eg[0] + p);
    P[0] = p; H[0] = h;
    for (int j = 1; j < N_HI; ++j) {
        const double de = eg[j] - eg[j - 1], mid = eg[j - 1] + 0.5 * de;
        double pm, sm;
        eosEval(b, e, mid, pm, sm);
        eosEval(b, e, eg[j], p, s);
        const double f1 = s / (eg[j] + p);
        h += de / 6.0 * (f0 + 4.0 * sm / (mid + pm) + f1);            // Simpson's rule
        P[j] = p; H[j] = h; f0 = f1;
        if (!(P[j] > P[j - 1] && H[j] > H[j - 1])) e.valid = 0;
    }
}

// =============================================================================
// 7. TOV INTEGRATION
//    TOV is written for the pseudo-enthalpy h (dh = dP/(eps+P)), with r still the
//    independent variable:
//        dh/dr = -(m + 4 pi r^3 P) / (r (r - 2m)),     dm/dr = 4 pi r^2 eps
//    This is the same equation as dP/dr, but h(r) stays smooth and crosses zero with
//    finite slope at the surface, so P = 0 is located without stiffness.
//    eps(h) and P(h) are linear interpolations in the two tables.
// =============================================================================
struct Cursor {                        // table view with cached bracket indices
    const Branch* b;
    const double *eg, *P, *H;
    int il, ih;
};

__host__ __device__ inline void eosAtH(Cursor& v, double h, double& P, double& eps) {
    if (h <= 0.0) { P = 0.0; eps = 0.0; return; }
    const bool low = h < v.H[0];
    const double* H = low ? v.b->lowH : v.H;
    const double* Pa = low ? v.b->lowP : v.P;
    const double* E = low ? v.b->lowEps : v.eg;
    const int n = low ? v.b->nLow : N_HI;
    int i = low ? v.il : v.ih;
    while (i > 0 && h < H[i]) --i;
    while (i < n - 2 && h >= H[i + 1]) ++i;
    if (low) v.il = i; else v.ih = i;
    const double t = (h - H[i]) / (H[i + 1] - H[i]);
    P = Pa[i] + t * (Pa[i + 1] - Pa[i]);
    eps = E[i] + t * (E[i + 1] - E[i]);
}

struct Vec { double h, m; };
__host__ __device__ inline Vec operator+(Vec a, Vec b) { return {a.h + b.h, a.m + b.m}; }
__host__ __device__ inline Vec operator*(double s, Vec a) { return {s * a.h, s * a.m}; }

__host__ __device__ inline Vec tovRhs(Cursor& v, double r, Vec y, bool& ok) {
    double P, eps;
    eosAtH(v, y.h, P, eps);
    const double den = r * (r - 2.0 * LSUN * y.m);
    ok = ok && den > 0.0;
    return {-(LSUN * y.m + 4.0 * PI * KAPPA * r * r * r * P) / den,
            4.0 * PI * (KAPPA / LSUN) * r * r * eps};
}

// One star of central energy density ec: gravitational mass M [Msun] and radius R [km].
__host__ __device__ inline int solveStar(const Branch& b, const double* eg, const double* Pt,
                                         const double* Ht, double ec, double& M, double& R) {
    M = 0.0; R = 0.0;
    const bool low = ec < eg[0];
    const double* E = low ? b.lowEps : eg;
    const double* Pa = low ? b.lowP : Pt;
    const double* H = low ? b.lowH : Ht;
    int lo = 0, hi = (low ? b.nLow : N_HI) - 1;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (E[mid] <= ec) lo = mid; else hi = mid; }
    const double t = (ec - E[lo]) / (E[lo + 1] - E[lo]);
    const double Pc = Pa[lo] + t * (Pa[lo + 1] - Pa[lo]);
    const double hc = H[lo] + t * (H[lo + 1] - H[lo]);
    Cursor v{&b, eg, Pt, Ht, low ? lo : b.nLow - 2, low ? 0 : lo};

    // regular series solution at the centre
    double r = TOV_R0, dr = TOV_DR0;
    Vec y{hc - 2.0 / 3.0 * PI * KAPPA * (ec + 3.0 * Pc) * r * r,
          4.0 / 3.0 * PI * (KAPPA / LSUN) * ec * r * r * r};

    for (int step = 0; step < TOV_MAX_STEPS; ++step) {
        bool ok = true;
        const Vec k1 = tovRhs(v, r, y, ok);
        const double s = fmin(dr, y.h / fabs(k1.h) + 1.0e-5);        // never jump far past the surface
        const Vec k2 = tovRhs(v, r + 0.25 * s, y + (0.25 * s) * k1, ok);
        const Vec k3 = tovRhs(v, r + 0.375 * s, y + s * ((3.0 / 32) * k1 + (9.0 / 32) * k2), ok);
        const Vec k4 = tovRhs(v, r + (12.0 / 13) * s,
            y + s * ((1932.0 / 2197) * k1 + (-7200.0 / 2197) * k2 + (7296.0 / 2197) * k3), ok);
        const Vec k5 = tovRhs(v, r + s,
            y + s * ((439.0 / 216) * k1 + (-8.0) * k2 + (3680.0 / 513) * k3 + (-845.0 / 4104) * k4), ok);
        const Vec k6 = tovRhs(v, r + 0.5 * s,
            y + s * ((-8.0 / 27) * k1 + 2.0 * k2 + (-3544.0 / 2565) * k3 + (1859.0 / 4104) * k4
                     + (-11.0 / 40) * k5), ok);
        if (!ok) return TOV_HORIZON;
        const Vec yn = y + s * ((16.0 / 135) * k1 + (6656.0 / 12825) * k3 + (28561.0 / 56430) * k4
                                + (-9.0 / 50) * k5 + (2.0 / 55) * k6);
        const Vec er = s * ((1.0 / 360) * k1 + (-128.0 / 4275) * k3 + (-2197.0 / 75240) * k4
                            + (1.0 / 50) * k5 + (2.0 / 55) * k6);
        const double err = fmax(fabs(er.h) / (TOV_ATOL + TOV_RTOL * fabs(y.h)),
                                fabs(er.m) / (TOV_ATOL + TOV_RTOL * fabs(y.m)));
        if (notFinite(err) || notFinite(yn.h) || notFinite(yn.m)) return TOV_NAN;
        if (err <= 1.0 || s <= TOV_DR_MIN) {                          // accept the step
            r += s; y = yn;
            if (y.h <= TOV_H_SURFACE) {                               // surface: linear root of h(r)
                R = r + y.h * r * (r - 2.0 * LSUN * y.m) / (LSUN * y.m);
                M = y.m;
                return (M > 0.0 && R > 2.0 * LSUN * M) ? TOV_OK : TOV_HORIZON;
            }
        }
        // step-size controller (single precision is enough for a heuristic)
        const float fac = err > 0.0 ? 0.9f * powf(static_cast<float>(err), -0.2f) : 4.0f;
        dr = fmax(TOV_DR_MIN, fmin(TOV_DR_MAX, s * static_cast<double>(fminf(4.0f, fmaxf(0.2f, fac)))));
    }
    return TOV_STEPS;
}

// Stars are ordered so that neighbouring threads share the central density (similar step counts).
__global__ void tovKernel(const Branch* br, const EosParams* par, const double* eg, const double* Pt,
                          const double* Ht, int nEos, long long first, long long count,
                          double* M, double* R, int* status) {
    const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const long long star = first + t;
    const int k = static_cast<int>(star / nEos), i = static_cast<int>(star % nEos);
    const size_t o = static_cast<size_t>(i) * N_CENTRAL + k;
    const EosParams& e = par[i];
    if (!e.valid) { M[o] = 0.0; R[o] = 0.0; status[o] = TOV_SKIPPED; return; }
    status[o] = solveStar(br[e.branch], eg, Pt + static_cast<size_t>(i) * N_HI,
                          Ht + static_cast<size_t>(i) * N_HI, centralEps(k), M[o], R[o]);
}

// =============================================================================
// 8. MAXIMUM MASS AND ACCEPTANCE
// =============================================================================
__global__ void summaryKernel(const EosParams* par, const double* M, const int* status,
                              Summary* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Summary s{0.0, 0.0, ST_BAD_EOS, 0, 0};
    if (par[i].valid) {
        const double* m = M + static_cast<size_t>(i) * N_CENTRAL;
        const int* st = status + static_cast<size_t>(i) * N_CENTRAL;
        int best = -1;
        for (int k = 0; k < N_CENTRAL; ++k) {
            if (st[k] != TOV_OK) { ++s.failedStars; continue; }
            if (best < 0 || m[k] > m[best]) best = k;
        }
        if (best >= 0) {
            s.mtov = m[best];
            s.epsAtMax = centralEps(best);
            s.atGridEdge = (best == N_CENTRAL - 1);
            if (best > 0 && best < N_CENTRAL - 1 && st[best - 1] == TOV_OK && st[best + 1] == TOV_OK) {
                const double den = m[best - 1] - 2.0 * m[best] + m[best + 1];   // parabola in ln eps_c
                const double dif = m[best - 1] - m[best + 1];
                if (den < 0.0) s.mtov -= dif * dif / (8.0 * den);
            }
        }
        s.status = s.failedStars ? ST_TOV_FAILED : (s.mtov >= M_ACCEPT ? ST_ACCEPTED : ST_LOW_MASS);
    }
    out[i] = s;
}

// =============================================================================
// 9. DATASET CONSTRUCTION (M-R sampling with observational noise, cs2 targets)
// =============================================================================
__global__ void datasetKernel(const Branch* br, const EosParams* par, const int* eosId,
                              const double* M, const double* R, const Pulsar* obs, int nObs,
                              double obsLo, double obsHi, unsigned long long seed, int obsPerEos,
                              int nRows, double* X, double* Y, double* E, int* bad) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nRows) return;
    const int a = row / obsPerEos, k = row % obsPerEos;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed ^ 0x9E3779B97F4A7C15ULL,
                static_cast<unsigned long long>(eosId[a]) * obsPerEos + k, 0ULL, &rng);
    auto uni = [&rng]() { return curand_uniform_double(&rng); };

    const double* m = M + static_cast<size_t>(a) * N_CENTRAL;
    const double* r = R + static_cast<size_t>(a) * N_CENTRAL;
    int top = 0;
    for (int j = 1; j < N_CENTRAL; ++j) if (m[j] > m[top]) top = j;
    const double lo = fmax(M_SAMPLE_MIN, fmax(obsLo, m[0])), hi = fmin(obsHi, m[top]);

    double pm[N_PAIRS], pr[N_PAIRS];
    bool ok = hi > lo;
    for (int q = 0; q < N_PAIRS; ++q) {
        int sel = -1;
        double mass = 0.0, radius = 0.0;
        for (int attempt = 0; ok && attempt < 100 && sel < 0; ++attempt) {
            mass = lo + uni() * (hi - lo);
            int count = 0;                                            // windows containing this mass
            for (int o = 0; o < nObs; ++o) if (fabs(mass - obs[o].M) <= obs[o].dM) ++count;
            if (!count) continue;
            int segs = 0;                                             // stable (rising) crossings
            for (int j = 0; j < top; ++j) if (m[j] < mass && mass <= m[j + 1]) ++segs;
            if (!segs) continue;
            int which = static_cast<int>(uni() * segs); if (which >= segs) which = segs - 1;
            for (int j = 0; j < top; ++j)
                if (m[j] < mass && mass <= m[j + 1] && which-- == 0) {
                    radius = r[j] + (r[j + 1] - r[j]) * (mass - m[j]) / (m[j + 1] - m[j]);
                    break;
                }
            int pick = static_cast<int>(uni() * count); if (pick >= count) pick = count - 1;
            for (int o = 0; o < nObs; ++o)
                if (fabs(mass - obs[o].M) <= obs[o].dM && pick-- == 0) { sel = o; break; }
        }
        if (sel < 0) { ok = false; pm[q] = 0.0; pr[q] = 0.0; continue; }
        pm[q] = mass + (2.0 * uni() - 1.0) * obs[sel].dM;
        pr[q] = radius + (2.0 * uni() - 1.0) * obs[sel].dR;
    }
    for (int q = 1; q < N_PAIRS; ++q) {                               // insertion sort by noisy mass
        const double km = pm[q], kr = pr[q];
        int j = q - 1;
        for (; j >= 0 && pm[j] > km; --j) { pm[j + 1] = pm[j]; pr[j + 1] = pr[j]; }
        pm[j + 1] = km; pr[j + 1] = kr;
    }
    for (int q = 0; q < N_PAIRS; ++q) {
        X[static_cast<size_t>(row) * 2 * N_PAIRS + 2 * q] = pm[q];
        X[static_cast<size_t>(row) * 2 * N_PAIRS + 2 * q + 1] = pr[q];
    }
    for (int t = 0; t < N_TARGETS; ++t) {
        const double eps = uni() * 10.0 * EPS0;
        double P, cs2;
        eosEval(br[par[a].branch], par[a], eps, P, cs2);
        E[static_cast<size_t>(row) * N_TARGETS + t] = eps;
        Y[static_cast<size_t>(row) * N_TARGETS + t] = cs2;
        if (notFinite(cs2) || cs2 < 0.0 || cs2 > 1.0) ok = false;
    }
    bad[row] = ok ? 0 : 1;
}

// =============================================================================
// 10. OUTPUT
// =============================================================================
class CsvWriter {                       // buffered; splits into _partNN files when too long
public:
    CsvWriter(const fs::path& dir, std::string stem, std::string header, long long totalRows,
              long long perFile)
        : dir_(dir), stem_(std::move(stem)), header_(std::move(header)), perFile_(perFile),
          split_(totalRows > perFile) {}
    ~CsvWriter() { if (f_) std::fclose(f_); }
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;

    void num(double v, int decimals) {
        char t[64];
        const auto res = std::to_chars(t, t + sizeof t, v, std::chars_format::fixed, decimals);
        put(t, res.ptr);
    }
    void integer(long long v) {
        char t[24];
        const auto res = std::to_chars(t, t + sizeof t, v);
        put(t, res.ptr);
    }
    void text(const char* s) { put(s, s + std::strlen(s)); }
    void endRow() {
        buf_ += '\n'; lineStart_ = true;
        if (++inFile_ == perFile_) finish();
        else if (buf_.size() > (1u << 22)) flush();
    }
    void finish() {
        if (!f_) return;
        flush();
        const int rc = std::fclose(f_);
        f_ = nullptr;
        if (rc != 0) throw std::runtime_error("could not close an output file (disk full?)");
    }
private:
    void put(const char* a, const char* b) {
        if (!f_) open();
        if (!lineStart_) buf_ += ',';
        buf_.append(a, b);
        lineStart_ = false;
    }
    void open() {
        char suffix[24] = "";
        if (split_) std::snprintf(suffix, sizeof suffix, "_part%02d", ++part_);
        const fs::path p = dir_ / (stem_ + suffix + ".csv");
        f_ = std::fopen(p.string().c_str(), "wb");
        if (!f_) throw std::runtime_error("cannot write " + p.string() + " (is it open in Excel?)");
        buf_ = header_ + "\n"; inFile_ = 0; lineStart_ = true;
    }
    void flush() {
        if (std::fwrite(buf_.data(), 1, buf_.size(), f_) != buf_.size())
            throw std::runtime_error("disk write failed (disk full?)");
        buf_.clear();
    }
    fs::path dir_;
    std::string stem_, header_, buf_;
    long long perFile_, inFile_ = 0;
    int part_ = 0;
    bool split_, lineStart_ = true;
    std::FILE* f_ = nullptr;
};

// =============================================================================
// 11. EXECUTION MANAGEMENT
// =============================================================================
static void cudaCheck(cudaError_t e, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error at line ") + std::to_string(line) + ": "
                                 + cudaGetErrorString(e));
}
#define CUDA_CHECK(call) cudaCheck((call), __LINE__)
#define KERNEL_DONE() do { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); } while (0)

template <class T>
class DeviceBuffer {                    // RAII device allocation
public:
    explicit DeviceBuffer(size_t n) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(p_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return p_; }
    void upload(const T* src, size_t n) { CUDA_CHECK(cudaMemcpy(p_, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(T* dst, size_t n) const { CUDA_CHECK(cudaMemcpy(dst, p_, n * sizeof(T), cudaMemcpyDeviceToHost)); }
private:
    T* p_ = nullptr;
};

static int gridFor(long long n) { return static_cast<int>((n + BLOCK - 1) / BLOCK); }
static double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Options {
    unsigned long long seed = 20241291ULL;
    int candidates = 40000, obsPerEos = 100;
    long long rowsPerFile = 1000000;
    std::string out = ".", bps, soft, stiff, pulsars;
};

static Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        const std::string k = argv[i];
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
        const std::string v = argv[i + 1];
        if (k == "--seed") o.seed = std::stoull(v);
        else if (k == "--candidates") o.candidates = std::stoi(v);
        else if (k == "--obs") o.obsPerEos = std::stoi(v);
        else if (k == "--rows-per-file") o.rowsPerFile = std::stoll(v);
        else if (k == "--out") o.out = v;
        else if (k == "--bps") o.bps = v;
        else if (k == "--cet-soft") o.soft = v;
        else if (k == "--cet-stiff") o.stiff = v;
        else if (k == "--pulsars") o.pulsars = v;
        else throw std::runtime_error("unknown option " + k);
    }
    if (o.candidates < 1 || o.obsPerEos < 1 || o.obsPerEos > 1000000 || o.rowsPerFile < 1)
        throw std::runtime_error("--candidates, --obs and --rows-per-file must be positive (obs <= 1e6)");
    return o;
}

struct Ensemble {
    std::vector<int> id;                // accepted EoS ids
    std::vector<EosParams> par;         // and their parameters
    std::vector<double> M, R, mtov;     // M, R: N_CENTRAL values per accepted EoS
    std::vector<Summary> all;           // every candidate
    std::vector<int> branch;            // every candidate
};

// Stage 1: generate, tabulate, solve TOV and filter, one batch of candidates at a time.
static Ensemble runEnsemble(const Options& opt, const DeviceBuffer<Branch>& dBr) {
    std::vector<double> eg(N_HI);
    for (int j = 0; j < N_HI; ++j) eg[j] = EPS0 * std::pow(EPSC_MAX / EPS0, double(j) / (N_HI - 1));

    const size_t bytesPerEos = 2 * N_HI * sizeof(double) + N_CENTRAL * (2 * sizeof(double) + sizeof(int))
                             + sizeof(EosParams) + sizeof(Summary);
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    const int batch = static_cast<int>(std::max<size_t>(1,
        std::min<size_t>({size_t(EOS_BATCH), size_t(opt.candidates), freeB / 2 / bytesPerEos})));
    std::printf("Stage 1: %d candidate EoSs, batches of %d (%.0f MB of GPU memory)\n",
                opt.candidates, batch, batch * double(bytesPerEos) / 1.0e6);

    DeviceBuffer<double> dEg(N_HI), dPt(size_t(batch) * N_HI), dHt(size_t(batch) * N_HI);
    DeviceBuffer<double> dM(size_t(batch) * N_CENTRAL), dR(size_t(batch) * N_CENTRAL);
    DeviceBuffer<int> dSt(size_t(batch) * N_CENTRAL);
    DeviceBuffer<EosParams> dPar(batch);
    DeviceBuffer<Summary> dSum(batch);
    dEg.upload(eg.data(), N_HI);

    Ensemble ens;
    std::vector<EosParams> hPar(batch);
    std::vector<Summary> hSum(batch);
    std::vector<double> hM(size_t(batch) * N_CENTRAL), hR(size_t(batch) * N_CENTRAL);
    long long chunk = 4096;             // stars per TOV launch, adapted to KERNEL_SECONDS
    const auto t0 = std::chrono::steady_clock::now();

    for (int first = 0; first < opt.candidates; first += batch) {
        const int n = std::min(batch, opt.candidates - first);
        generateEosKernel<<<gridFor(n), BLOCK>>>(dBr.get(), dPar.get(), opt.seed, first, n);
        KERNEL_DONE();
        buildTablesKernel<<<gridFor(n), BLOCK>>>(dBr.get(), dPar.get(), dEg.get(), dPt.get(), dHt.get(), n);
        KERNEL_DONE();

        const long long total = static_cast<long long>(n) * N_CENTRAL;
        for (long long done = 0; done < total;) {
            const long long c = std::min(chunk, total - done);
            const auto tk = std::chrono::steady_clock::now();
            tovKernel<<<gridFor(c), BLOCK>>>(dBr.get(), dPar.get(), dEg.get(), dPt.get(), dHt.get(), n,
                                             done, c, dM.get(), dR.get(), dSt.get());
            KERNEL_DONE();
            done += c;
            if (c == chunk) {
                const double scale = std::min(4.0, KERNEL_SECONDS / std::max(secondsSince(tk), 1.0e-4));
                chunk = std::clamp(static_cast<long long>(chunk * scale), 2048LL, 1048576LL);
            }
        }
        summaryKernel<<<gridFor(n), BLOCK>>>(dPar.get(), dM.get(), dSt.get(), dSum.get(), n);
        KERNEL_DONE();

        dPar.download(hPar.data(), n);
        dSum.download(hSum.data(), n);
        dM.download(hM.data(), size_t(n) * N_CENTRAL);
        dR.download(hR.data(), size_t(n) * N_CENTRAL);
        for (int i = 0; i < n; ++i) {
            ens.all.push_back(hSum[i]);
            ens.branch.push_back(hPar[i].branch);
            if (hSum[i].status != ST_ACCEPTED) continue;
            ens.id.push_back(first + i);
            ens.par.push_back(hPar[i]);
            ens.mtov.push_back(hSum[i].mtov);
            const size_t off = size_t(i) * N_CENTRAL;
            ens.M.insert(ens.M.end(), hM.begin() + off, hM.begin() + off + N_CENTRAL);
            ens.R.insert(ens.R.end(), hR.begin() + off, hR.begin() + off + N_CENTRAL);
        }
        std::printf("\r  %d / %d done, %zu accepted, %.1f s   ", first + n, opt.candidates,
                    ens.id.size(), secondsSince(t0));
        std::fflush(stdout);
    }
    std::printf("\n");
    return ens;
}

static void writeEnsembleFiles(const Options& opt, const Ensemble& ens, const std::vector<Branch>& br) {
    const fs::path out = opt.out;
    static const char* BR[2] = {"soft", "stiff"};
    static const char* ST[4] = {"accepted", "rejected_mtov_below_2", "rejected_tov_failure",
                                "rejected_invalid_eos"};
    CsvWriter status(out, "eos_status", "eos_id,cet_branch,outcome,M_TOV_Msun,eps_c_at_max_MeVfm3",
                     static_cast<long long>(ens.all.size()), opt.rowsPerFile);
    for (size_t i = 0; i < ens.all.size(); ++i) {
        status.integer(static_cast<long long>(i));
        status.text(BR[ens.branch[i]]);
        status.text(ST[ens.all[i].status]);
        status.num(ens.all[i].mtov, 5);
        status.num(ens.all[i].epsAtMax, 3);
        status.endRow();
    }
    status.finish();

    const long long nAcc = static_cast<long long>(ens.id.size());
    CsvWriter mr(out, "accepted_mr_sequences", "eos_id,eps_c_MeVfm3,M_Msun,R_km",
                 nAcc * N_CENTRAL, opt.rowsPerFile);
    CsvWriter knots(out, "accepted_eos_knots",
                    "eos_id,cet_branch,eps_join,P_join,cs2_join,cs2_2.5e0,cs2_4e0,cs2_5.5e0,cs2_7e0,"
                    "cs2_8.5e0,cs2_10e0,cs2_25e0,cs2_55e0,cs2_90e0,M_TOV_Msun", nAcc, opt.rowsPerFile);
    for (long long a = 0; a < nAcc; ++a) {
        for (int k = 0; k < N_CENTRAL; ++k) {
            mr.integer(ens.id[a]);
            mr.num(centralEps(k), 4);
            mr.num(ens.M[a * N_CENTRAL + k], 6);
            mr.num(ens.R[a * N_CENTRAL + k], 5);
            mr.endRow();
        }
        const EosParams& e = ens.par[a];
        knots.integer(ens.id[a]);
        knots.text(BR[e.branch]);
        knots.num(br[e.branch].epsB, 4);
        knots.num(e.p[0], 6);
        for (int k = 0; k < N_KNOTS; ++k) knots.num(e.cs2[k], 8);
        knots.num(ens.mtov[a], 5);
        knots.endRow();
    }
    mr.finish();
    knots.finish();
}

// Stage 2: build and write the dataset for the accepted EoSs, in chunks.
static long long writeDataset(const Options& opt, const Ensemble& ens, const DeviceBuffer<Branch>& dBr,
                              const std::vector<Pulsar>& obs) {
    const int nAcc = static_cast<int>(ens.id.size());
    const long long totalRows = static_cast<long long>(nAcc) * opt.obsPerEos;
    std::printf("Stage 2: %lld dataset rows (about %.2f GB for the two row files)\n",
                totalRows, totalRows * 420.0 / 1.0e9);

    std::string hx, he = "row_id,eos_id,obs_id";
    for (int q = 1; q <= N_PAIRS; ++q) hx += "M" + std::to_string(q) + ",R" + std::to_string(q) + ",";
    for (int t = 1; t <= N_TARGETS; ++t) {
        hx += "cs2_" + std::to_string(t) + (t < N_TARGETS ? "," : "");
        he += ",eps_" + std::to_string(t);
    }
    CsvWriter data(opt.out, "neutron_star_dataset", hx, totalRows, opt.rowsPerFile);
    CsvWriter epsf(opt.out, "sampled_energy_densities", he, totalRows, opt.rowsPerFile);
    if (nAcc == 0) return 0;

    double obsLo = 1.0e9, obsHi = 0.0;
    for (const Pulsar& p : obs) { obsLo = std::min(obsLo, p.M - p.dM); obsHi = std::max(obsHi, p.M + p.dM); }

    const int eosPerChunk = std::max(1, ROW_CHUNK / opt.obsPerEos);
    const size_t maxRows = size_t(eosPerChunk) * opt.obsPerEos;
    DeviceBuffer<Pulsar> dObs(obs.size());
    DeviceBuffer<EosParams> dPar(eosPerChunk);
    DeviceBuffer<int> dId(eosPerChunk), dBad(maxRows);
    DeviceBuffer<double> dM(size_t(eosPerChunk) * N_CENTRAL), dR(size_t(eosPerChunk) * N_CENTRAL);
    DeviceBuffer<double> dX(maxRows * 2 * N_PAIRS), dY(maxRows * N_TARGETS), dE(maxRows * N_TARGETS);
    dObs.upload(obs.data(), obs.size());

    std::vector<double> X(maxRows * 2 * N_PAIRS), Y(maxRows * N_TARGETS), E(maxRows * N_TARGETS);
    std::vector<int> bad(maxRows);
    long long rowId = 0, skipped = 0;
    for (int a0 = 0; a0 < nAcc; a0 += eosPerChunk) {
        const int na = std::min(eosPerChunk, nAcc - a0);
        const int rows = na * opt.obsPerEos;
        dPar.upload(ens.par.data() + a0, na);
        dId.upload(ens.id.data() + a0, na);
        dM.upload(ens.M.data() + size_t(a0) * N_CENTRAL, size_t(na) * N_CENTRAL);
        dR.upload(ens.R.data() + size_t(a0) * N_CENTRAL, size_t(na) * N_CENTRAL);
        datasetKernel<<<gridFor(rows), BLOCK>>>(dBr.get(), dPar.get(), dId.get(), dM.get(), dR.get(),
            dObs.get(), static_cast<int>(obs.size()), obsLo, obsHi, opt.seed, opt.obsPerEos, rows,
            dX.get(), dY.get(), dE.get(), dBad.get());
        KERNEL_DONE();
        dX.download(X.data(), size_t(rows) * 2 * N_PAIRS);
        dY.download(Y.data(), size_t(rows) * N_TARGETS);
        dE.download(E.data(), size_t(rows) * N_TARGETS);
        dBad.download(bad.data(), rows);

        for (int row = 0; row < rows; ++row) {
            if (bad[row]) { ++skipped; continue; }
            for (int c = 0; c < 2 * N_PAIRS; ++c) data.num(X[size_t(row) * 2 * N_PAIRS + c], 6);
            for (int t = 0; t < N_TARGETS; ++t) data.num(Y[size_t(row) * N_TARGETS + t], 6);
            data.endRow();
            epsf.integer(rowId++);
            epsf.integer(ens.id[a0 + row / opt.obsPerEos]);
            epsf.integer(row % opt.obsPerEos);
            for (int t = 0; t < N_TARGETS; ++t) epsf.num(E[size_t(row) * N_TARGETS + t], 6);
            epsf.endRow();
        }
        std::printf("\r  %lld / %lld rows written   ", rowId, totalRows);
        std::fflush(stdout);
    }
    data.finish();
    epsf.finish();
    std::printf("\n");
    if (skipped) std::printf("  WARNING: %lld rows had no valid sample and were skipped\n", skipped);
    return rowId;
}

static void writeSummary(const Options& opt, const Ensemble& ens, long long rows) {
    long long count[4] = {0, 0, 0, 0}, failedStars = 0, edge = 0, tried[2] = {0, 0}, kept[2] = {0, 0};
    for (size_t i = 0; i < ens.all.size(); ++i) {
        const Summary& s = ens.all[i];
        ++count[s.status];
        failedStars += s.failedStars;
        ++tried[ens.branch[i]];
        if (s.status == ST_ACCEPTED) { ++kept[ens.branch[i]]; edge += s.atGridEdge; }
    }
    const long long n = static_cast<long long>(ens.all.size());
    const double rejPct = 100.0 * (n - count[ST_ACCEPTED]) / n;
    const std::pair<const char*, long long> items[] = {
        {"candidate_eos", n}, {"accepted_eos", count[ST_ACCEPTED]},
        {"rejected_eos", n - count[ST_ACCEPTED]}, {"rejected_mtov_below_2Msun", count[ST_LOW_MASS]},
        {"rejected_tov_failure", count[ST_TOV_FAILED]}, {"rejected_invalid_eos", count[ST_BAD_EOS]},
        {"failed_tov_integrations", failedStars}, {"accepted_with_max_at_grid_edge", edge},
        {"soft_candidates", tried[0]}, {"soft_accepted", kept[0]},
        {"stiff_candidates", tried[1]}, {"stiff_accepted", kept[1]},
        {"dataset_rows", rows}};
    CsvWriter w(opt.out, "eos_acceptance_summary", "quantity,value", 16, 1000000);
    for (const auto& it : items) { w.text(it.first); w.integer(it.second); w.endRow(); }
    w.text("rejection_percent"); w.num(rejPct, 3); w.endRow();
    w.text("random_seed"); w.text(std::to_string(opt.seed).c_str()); w.endRow();
    w.finish();
    std::printf("Accepted %lld of %lld EoSs (rejection %.2f %%), %lld failed TOV integrations\n",
                count[ST_ACCEPTED], n, rejPct, failedStars);
}

int main(int argc, char** argv) {
    try {
        const Options opt = parseArgs(argc, argv);
        fs::create_directories(opt.out);
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s (compute %d.%d, %.1f GB), seed %llu\n", prop.name, prop.major, prop.minor,
                    prop.totalGlobalMem / 1073741824.0, opt.seed);

        // input tables -> two CET branches
        const auto bps = loadEosTable(opt.bps, BPS_TABLE);
        const std::vector<Point> joined[2] = {
            joinTables(bps, loadEosTable(opt.soft, CET_SOFT), "soft"),
            joinTables(bps, loadEosTable(opt.stiff, CET_STIFF), "stiff")};
        std::vector<Pulsar> obs(std::begin(PULSARS), std::end(PULSARS));
        if (!opt.pulsars.empty()) {
            obs.clear();
            for (const auto& r : readCsv(opt.pulsars, 1, 4)) obs.push_back({r[0], r[1], r[2], r[3]});
        }

        std::vector<Branch> br(2);
        for (int c = 0; c < 2; ++c) {
            br[c].n = static_cast<int>(joined[c].size());
            for (int i = 0; i < br[c].n; ++i) { br[c].x[i] = joined[c][i].eps; br[c].y[i] = joined[c][i].P; }
        }
        DeviceBuffer<Branch> dBr(2);
        dBr.upload(br.data(), 2);
        prepareBranchKernel<<<1, 2>>>(dBr.get());
        KERNEL_DONE();
        dBr.download(br.data(), 2);
        for (int c = 0; c < 2; ++c) {
            const Branch& b = br[c];
            std::printf("%s CET: eps0 P=%.4f cs2=%.5f | 1.1n0 eps=%.1f P=%.4f cs2 quadratic=%.5f table=%.5f\n",
                        c ? "stiff" : "soft ", b.pA, b.sA, b.epsB, b.pB, b.sB, b.sBtable);
            if (!b.ok) throw std::runtime_error("low-density EoS is not monotonic/causal; check the tables");
        }

        const Ensemble ens = runEnsemble(opt, dBr);
        writeEnsembleFiles(opt, ens, br);
        const long long rows = writeDataset(opt, ens, dBr, obs);
        writeSummary(opt, ens, rows);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
