#ifndef GS_ONLINE_H
#define GS_ONLINE_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ── lag-level accumulator ──────────────────────────────────────
struct LagData {
    std::vector<double> counts_x;  // histogram bins for dx (signed, [-dmax, dmax))
    std::vector<double> counts_y;  // histogram bins for dy (signed, [-dmax, dmax))
    std::vector<double> x2_sums;   // per-bin Σ dx²
    std::vector<double> y2_sums;   // per-bin Σ dy²
    double msd_x_sum = 0.0;        // Σ dx² over all origins (including |dx| >= dmax)
    double msd_y_sum = 0.0;        // Σ dy² over all origins (including |dy| >= dmax)
    std::uint64_t n_valid = 0;     // number of origin samples accumulated
};

// ── on-the-fly Gs_x(x,t) / Gs_y(y,t) accumulator ────────────────────────────
//
// Computes the self-van Hove correlation function separately in x and y
// directions (signed displacement histograms) instead of the radial version.
// rmax in the constructor is interpreted as dmax: the maximum |displacement|
// in either direction.  Bins cover the signed range [-dmax, +dmax).
//
// Output: write_results(stem, header) writes two files
//   stem.gs_x.dat  — Gs_x(x, t)
//   stem.gs_y.dat  — Gs_y(y, t)
//
class GsAccumulator {
public:
    // Select ~n_lags log-spaced lag times from the given sample_times array.
    static std::vector<std::uint64_t> select_lag_times(
            const std::vector<std::uint64_t> &sample_times,
            std::uint32_t n_lags);

    GsAccumulator(std::uint32_t num_bins, double rmax,
                  const std::vector<std::uint64_t> &lag_times,
                  std::uint64_t max_time,
                  std::uint32_t n_origins_max = 500,
                  std::uint32_t max_live = 10,
                  std::uint32_t box_m = 0,
                  std::uint32_t box_n = 0,
                  bool reflect_shell_correction = false);

    // Call at the start of each walker trajectory.
    void begin_walker(std::int32_t start_x, std::int32_t start_y,
                      std::int32_t dx0, std::int32_t dy0);

    // Call at every simulation step with the walker's unfolded coordinates.
    void on_timestep(std::uint64_t t, std::int32_t dx, std::int32_t dy);

    // Write all accumulated Gs histograms to a file.
    void write_results(const std::string &path,
                       const std::vector<std::string> &header_lines) const;

    bool empty() const { return valid_lags_.empty(); }
    std::size_t num_lags() const { return valid_lags_.size(); }

private:
    std::uint32_t num_bins_;
    double dmax_;        // max |displacement| in x or y; bins cover [-dmax, +dmax)
    double bin_width_;   // = 2*dmax / num_bins
    std::vector<double> edges_;    // num_bins_+1 signed edges
    std::vector<double> centers_;  // num_bins_ centers
    std::uint32_t box_m_;
    std::uint32_t box_n_;
    bool reflect_shell_correction_;

    std::vector<std::uint64_t> valid_lags_;
    std::unordered_map<std::uint64_t, LagData> lag_data_;
    std::vector<std::pair<double, double>> start_positions_;
    // Actual walker position at every origin save event (one entry per unique save-time per walker)
    std::vector<std::pair<double, double>> origin_positions_;
    // Current walker's absolute starting cell (used to reconstruct abs position from unfolded dx,dy)
    double walker_start_x_ = 0.0;
    double walker_start_y_ = 0.0;

    // Schedule tables (built once in constructor)
    // save_schedule_[t] = list of lag values for which we must save a snapshot at time t
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> save_schedule_;
    // compute_schedule_[t] = list of (lag, t0) pairs to compute displacement at time t
    std::unordered_map<std::uint64_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>> compute_schedule_;
    // All time steps where we need to do something
    std::unordered_set<std::uint64_t> action_times_;

    // Per-walker snapshot buffers:  buffers_[lag][t0] = (dx, dy)
    std::unordered_map<std::uint64_t,
        std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>>> buffers_;
};

#endif // GS_ONLINE_H
