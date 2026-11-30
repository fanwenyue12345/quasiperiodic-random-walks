#include "gs_online.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>

namespace {

// ── 1D 离散格点 shell 计数（反射边界，单方向） ───────────────────
// 对于格子中的起点 coord0，沿该轴可达的整数位移 d 须满足
//   0 <= coord0 + d <= box_size - 1
// 对所有采样起点取平均，得到每个 signed bin 的有效格点数（即有多少整数 d 落入该 bin）。
static std::vector<double> compute_lattice_reflect_shell_areas_1d(
        const std::vector<double> &edges,
        const std::vector<double> &origin_coords,
        std::uint32_t box_size) {
    const std::size_t n_bins = edges.size() > 0 ? edges.size() - 1 : 0;
    std::vector<double> shell_counts(n_bins, 0.0);
    if (n_bins == 0 || origin_coords.empty() || box_size == 0) {
        return shell_counts;
    }

    const double dmax = edges.back();   // edges covers [-dmax, +dmax]
    const int max_d_int = static_cast<int>(std::ceil(dmax));
    const double bin_width = (edges.back() - edges.front()) / static_cast<double>(n_bins);

    const std::size_t max_sample = 2000;
    std::vector<double> sampled;
    sampled.reserve(std::min(origin_coords.size(), max_sample));
    if (origin_coords.size() <= max_sample) {
        sampled = origin_coords;
    } else {
        const double step = static_cast<double>(origin_coords.size()) / static_cast<double>(max_sample);
        for (std::size_t i = 0; i < max_sample; ++i) {
            std::size_t idx = static_cast<std::size_t>(std::floor(i * step));
            if (idx >= origin_coords.size()) idx = origin_coords.size() - 1;
            sampled.push_back(origin_coords[idx]);
        }
    }

    for (const double pos : sampled) {
        const int c0 = static_cast<int>(std::round(pos));
        const int d_lo = std::max(-c0, -max_d_int);
        const int d_hi = std::min(static_cast<int>(box_size) - 1 - c0, max_d_int);
        for (int d = d_lo; d <= d_hi; ++d) {
            const double df = static_cast<double>(d);
            if (df < edges.front() || df >= edges.back()) continue;
            const auto b = static_cast<std::uint32_t>((df - edges.front()) / bin_width);
            if (b < n_bins) shell_counts[b] += 1.0;
        }
    }

    const double n_samp = static_cast<double>(sampled.size());
    for (auto &s : shell_counts) s /= n_samp;

    return shell_counts;
}

}  // namespace

// ── select_lag_times ───────────────────────────────────────────
std::vector<std::uint64_t> GsAccumulator::select_lag_times(
        const std::vector<std::uint64_t> &sample_times,
        std::uint32_t n_lags) {
    if (sample_times.empty() || n_lags == 0) return {};

    // Build unique positive lag values from all pairwise time differences.
    std::unordered_set<std::uint64_t> all_lags;
    for (std::size_t i = 0; i < sample_times.size(); ++i) {
        for (std::size_t j = i + 1; j < sample_times.size(); ++j) {
            std::uint64_t diff = sample_times[j] - sample_times[i];
            if (diff > 0) all_lags.insert(diff);
        }
    }

    std::vector<std::uint64_t> pos;
    pos.reserve(all_lags.size());
    for (auto lag : all_lags) {
        pos.push_back(lag);
    }
    if (pos.empty()) {
        for (auto t : sample_times) {
            if (t > 0) pos.push_back(t);
        }
        if (pos.empty()) return {};
    }

    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());

    if (pos.size() <= n_lags) return pos;

    // Pick ~n_lags log-spaced values
    const double log_lo = std::log(static_cast<double>(pos.front()));
    const double log_hi = std::log(static_cast<double>(pos.back()));
    std::vector<std::uint64_t> chosen;
    std::unordered_set<std::uint64_t> chosen_set;
    for (std::uint32_t i = 0; i < n_lags; ++i) {
        double frac = static_cast<double>(i) / static_cast<double>(n_lags - 1);
        double target = std::exp(log_lo + frac * (log_hi - log_lo));
        // Find closest in pos
        auto it = std::lower_bound(pos.begin(), pos.end(),
                                   static_cast<std::uint64_t>(std::llround(target)));
        std::uint64_t best;
        if (it == pos.end()) {
            best = pos.back();
        } else if (it == pos.begin()) {
            best = pos.front();
        } else {
            auto prev = std::prev(it);
            best = (target - static_cast<double>(*prev) <=
                    static_cast<double>(*it) - target) ? *prev : *it;
        }
        if (chosen_set.find(best) == chosen_set.end()) {
            chosen_set.insert(best);
            chosen.push_back(best);
        }
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

// ── constructor ────────────────────────────────────────────────
GsAccumulator::GsAccumulator(std::uint32_t num_bins, double rmax,
                             const std::vector<std::uint64_t> &lag_times,
                             std::uint64_t max_time,
                             std::uint32_t n_origins_max,
                     std::uint32_t max_live,
                     std::uint32_t box_m,
                     std::uint32_t box_n,
                     bool reflect_shell_correction)
    : num_bins_(num_bins), dmax_(rmax),
    bin_width_(2.0 * rmax / num_bins),   // bins cover [-dmax, +dmax)
    box_m_(box_m), box_n_(box_n),
    reflect_shell_correction_(reflect_shell_correction)
{
    // Build signed bin edges and centers: [-dmax, +dmax)
    edges_.resize(num_bins_ + 1);
    centers_.resize(num_bins_);
    for (std::uint32_t i = 0; i <= num_bins_; ++i) {
        edges_[i] = -dmax_ + bin_width_ * i;
    }
    for (std::uint32_t i = 0; i < num_bins_; ++i) {
        centers_[i] = 0.5 * (edges_[i] + edges_[i + 1]);
    }

    // Build schedule for each valid lag
    std::uint64_t total_origins = 0;
    for (auto lag : lag_times) {
        if (lag == 0 || lag > max_time) continue;
        valid_lags_.push_back(lag);

        std::uint64_t available = max_time - lag;
        std::uint64_t stride = 1;
        if (max_live > 0 && lag / max_live > stride)
            stride = lag / max_live;
        if (n_origins_max > 0 && available / n_origins_max > stride)
            stride = available / n_origins_max;
        if (stride == 0) stride = 1;

        LagData ld;
        ld.counts_x.assign(num_bins_, 0.0);
        ld.counts_y.assign(num_bins_, 0.0);
        ld.x2_sums.assign(num_bins_, 0.0);
        ld.y2_sums.assign(num_bins_, 0.0);
        lag_data_[lag] = ld;

        std::uint64_t t0 = 0;
        std::uint64_t n_org = 0;
        while (t0 + lag <= max_time) {
            save_schedule_[t0].push_back(lag);
            std::uint64_t t_end = t0 + lag;
            compute_schedule_[t_end].push_back({lag, t0});
            action_times_.insert(t0);
            action_times_.insert(t_end);
            t0 += stride;
            n_org++;
        }
        total_origins += n_org;
    }

    std::cerr << "[GsOnline] " << valid_lags_.size() << " lags, ~"
              << total_origins << " total origin-saves per walker" << std::endl;
}

// ── begin_walker ───────────────────────────────────────────────
void GsAccumulator::begin_walker(std::int32_t start_x, std::int32_t start_y,
                                 std::int32_t dx0, std::int32_t dy0) {
    walker_start_x_ = static_cast<double>(start_x);
    walker_start_y_ = static_cast<double>(start_y);
    start_positions_.push_back({walker_start_x_, walker_start_y_});

    // Clear all snapshot buffers
    buffers_.clear();
    for (auto lag : valid_lags_) {
        buffers_[lag] = {};
    }
    // Process t=0 save events
    auto it = save_schedule_.find(0);
    if (it != save_schedule_.end()) {
        origin_positions_.push_back({
            walker_start_x_ + static_cast<double>(dx0),
            walker_start_y_ + static_cast<double>(dy0)
        });
        for (auto lag : it->second) {
            buffers_[lag][0] = {dx0, dy0};
        }
    }
}

// ── on_timestep ────────────────────────────────────────────────
void GsAccumulator::on_timestep(std::uint64_t t, std::int32_t dx, std::int32_t dy) {
    if (action_times_.find(t) == action_times_.end()) return;

    // Save snapshots
    auto save_it = save_schedule_.find(t);
    if (save_it != save_schedule_.end()) {
        // Record the walker's absolute position at this origin time (once per save event,
        // regardless of how many lags reuse this t0). Used later for reflect area correction.
        origin_positions_.push_back({
            walker_start_x_ + static_cast<double>(dx),
            walker_start_y_ + static_cast<double>(dy)
        });
        for (auto lag : save_it->second) {
            buffers_[lag][t] = {dx, dy};
        }
    }

    // Compute displacements and accumulate histogram
    auto comp_it = compute_schedule_.find(t);
    if (comp_it != compute_schedule_.end()) {
        for (auto &pair : comp_it->second) {
            std::uint64_t lag = pair.first;
            std::uint64_t t0 = pair.second;

            auto buf_it = buffers_.find(lag);
            if (buf_it == buffers_.end()) continue;
            auto snap_it = buf_it->second.find(t0);
            if (snap_it == buf_it->second.end()) continue;

            std::int32_t dx0 = snap_it->second.first;
            std::int32_t dy0 = snap_it->second.second;
            buf_it->second.erase(snap_it);  // release snapshot

            double ddx = static_cast<double>(dx - dx0);
            double ddy = static_cast<double>(dy - dy0);

            // X direction: signed bin for ddx in [-dmax, +dmax)
            {
                double shifted = ddx + dmax_;
                if (shifted >= 0.0 && shifted < 2.0 * dmax_) {
                    auto bin = static_cast<std::uint32_t>(shifted / bin_width_);
                    if (bin >= num_bins_) bin = num_bins_ - 1;
                    lag_data_[lag].counts_x[bin] += 1.0;
                    lag_data_[lag].x2_sums[bin] += ddx * ddx;
                }
                lag_data_[lag].msd_x_sum += ddx * ddx;
            }
            // Y direction: signed bin for ddy in [-dmax, +dmax)
            {
                double shifted = ddy + dmax_;
                if (shifted >= 0.0 && shifted < 2.0 * dmax_) {
                    auto bin = static_cast<std::uint32_t>(shifted / bin_width_);
                    if (bin >= num_bins_) bin = num_bins_ - 1;
                    lag_data_[lag].counts_y[bin] += 1.0;
                    lag_data_[lag].y2_sums[bin] += ddy * ddy;
                }
                lag_data_[lag].msd_y_sum += ddy * ddy;
            }
            lag_data_[lag].n_valid += 1;
        }
    }
}

// ── write_results ──────────────────────────────────────────────
// Writes two files:
//   path_stem + ".gs_x.dat"  —  Gs_x(x, t): signed displacement in x
//   path_stem + ".gs_y.dat"  —  Gs_y(y, t): signed displacement in y
//
// columns: lag_time  bin_center  bin_edge_lo  bin_edge_hi  raw_count
//          prob_mass  gs_per_site  cumulative_prob  n_origins
//          msd_direct  msd_from_gs
//
// gs_per_site = prob_mass / shell_area_1d[b]
//   where shell_area_1d[b] = expected number of lattice sites in bin b
//   accessible from a random origin (reflects BC: triangular distribution;
//   periodic BC: flat).
//
void GsAccumulator::write_results(const std::string &path,
                                  const std::vector<std::string> &header_lines) const {
    // Helper lambda: writes one direction file.
    // 'direction': 'x' or 'y'
    // 'counts_vec' / 'd2_sums_vec': per-lag data accessor
    // 'msd_sum_fn': per-lag msd_sum accessor
    // 'box_size_1d': box_m_ for x, box_n_ for y
    // 'origin_coords_1d': x-coordinates or y-coordinates of origin_positions_

    auto write_direction = [&](const std::string &fpath, char direction,
                               std::uint32_t box_size_1d,
                               const std::vector<double> &origin_coords_1d) {
        std::ofstream out(fpath);
        if (!out.is_open()) {
            std::cerr << "Error: cannot open " << fpath << " for writing" << std::endl;
            return;
        }

        for (auto &line : header_lines) {
            out << line << "\n";
        }
        out << "# gs_mode=directional\n";
        out << "# direction=" << direction << "\n";
        out << "# num_bins=" << num_bins_ << "  dmax=" << dmax_ << "\n";
        out << "# shell_mode=" << (reflect_shell_correction_ ? "lattice_reflect_1d" : "lattice_periodic_1d") << "\n";
        out << "# columns: lag_time  bin_center  bin_edge_lo  bin_edge_hi  raw_count  prob_mass  gs_per_site  cumulative_prob  n_origins  msd_direct  msd_from_gs\n";

        // 1D shell areas for this direction
        std::vector<double> shell_areas(num_bins_, 0.0);
        if (reflect_shell_correction_) {
            const std::vector<double> &origins_1d = !origin_coords_1d.empty()
                                                    ? origin_coords_1d
                                                    : std::vector<double>{};
            if (!origins_1d.empty()) {
                shell_areas = compute_lattice_reflect_shell_areas_1d(edges_, origins_1d, box_size_1d);
            }
        } else {
            // Periodic: every integer displacement is equally valid.
            // Shell area[b] = number of integers in [edges_[b], edges_[b+1]).
            for (std::uint32_t b = 0; b < num_bins_; ++b) {
                int lo = static_cast<int>(std::ceil(edges_[b]));
                int hi = static_cast<int>(std::floor(edges_[b + 1]));
                if (edges_[b + 1] == std::floor(edges_[b + 1])) hi--;  // open right edge
                shell_areas[b] = (hi >= lo) ? static_cast<double>(hi - lo + 1) : 0.0;
            }
        }
        for (std::uint32_t b = 0; b < num_bins_; ++b) {
            if (shell_areas[b] <= 0.0) shell_areas[b] = 1e-30;
        }

        char buf[256];
        for (auto lag : valid_lags_) {
            auto it = lag_data_.find(lag);
            if (it == lag_data_.end()) continue;
            const LagData &ld = it->second;
            if (ld.n_valid == 0) continue;

            const std::vector<double> &counts = (direction == 'x') ? ld.counts_x : ld.counts_y;
            const std::vector<double> &d2sums  = (direction == 'x') ? ld.x2_sums  : ld.y2_sums;
            const double msd_sum_dir  = (direction == 'x') ? ld.msd_x_sum : ld.msd_y_sum;

            const double nv = static_cast<double>(ld.n_valid);
            const double msd_direct = msd_sum_dir / nv;

            double total_d2_in_dmax = 0.0, total_count_in_dmax = 0.0;
            for (std::uint32_t b = 0; b < num_bins_; ++b) {
                total_d2_in_dmax    += d2sums[b];
                total_count_in_dmax += counts[b];
            }
            const double msd_from_gs = (total_count_in_dmax > 0.0)
                                       ? total_d2_in_dmax / total_count_in_dmax : 0.0;

            std::vector<double> avg_counts(num_bins_);
            double norm = 0.0;
            for (std::uint32_t b = 0; b < num_bins_; ++b) {
                avg_counts[b] = counts[b] / nv;
                norm += avg_counts[b];
            }

            out << "# lag_time=" << lag
                << " n_valid=" << ld.n_valid
                << " norm=" << norm
                << " MSD_direct=" << msd_direct
                << " MSD_Gs=" << msd_from_gs
                << "\n";

            double cumulative = 0.0;
            for (std::uint32_t b = 0; b < num_bins_; ++b) {
                const double prob_mass  = avg_counts[b];
                const double gs_per_site = prob_mass / shell_areas[b];
                cumulative += prob_mass;

                std::snprintf(buf, sizeof(buf),
                              "%llu  %.6e  %.6e  %.6e  %.6e  %.12e  %.12e  %.12e  %llu  %.6e  %.6e",
                              static_cast<unsigned long long>(lag),
                              centers_[b], edges_[b], edges_[b + 1],
                              counts[b],
                              prob_mass,
                              gs_per_site,
                              cumulative,
                              static_cast<unsigned long long>(ld.n_valid),
                              msd_direct,
                              msd_from_gs);
                out << buf << "\n";
            }
        }
        out.close();
    };

    // Extract 1D origin coordinate lists from origin_positions_
    const auto &pos_src = !origin_positions_.empty() ? origin_positions_ : start_positions_;
    std::vector<double> ox, oy;
    ox.reserve(pos_src.size());
    oy.reserve(pos_src.size());
    for (const auto &p : pos_src) {
        ox.push_back(p.first);
        oy.push_back(p.second);
    }

    write_direction(path + ".gs_x.dat", 'x', box_m_, ox);
    write_direction(path + ".gs_y.dat", 'y', box_n_, oy);
}

