//
// Created by farrelljd on 26/02/2026.
//

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <random>
#include <fstream>
#include <string>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lattice.h"
#include "gs_online.h"

std::mt19937 gen;

struct Statistic {
    double sum = 0.0;
    double sum2 = 0.0;
    std::uint64_t count = 0;

    void sample(const double value) {
        sum += value;
        sum2 += value * value;
        count++;
    }

    double mean() const {
        return sum / static_cast<double>(count);
    }

    double sem() const {
        const double dcount = static_cast<double>(count);
        return sqrt(sum2 / dcount - mean() * mean()) / sqrt(dcount);
    }
};

static std::vector<std::uint64_t> build_increment_sample_times(const std::uint64_t max_time,
                                                               const std::uint32_t linear_cutoff,
                                                               const std::uint32_t log_sample_count) {
    std::vector<std::uint64_t> sample_times;
    if (max_time == 0) {
        return sample_times;
    }

    const std::uint64_t linear_limit = std::min<std::uint64_t>(max_time, linear_cutoff);
    sample_times.reserve(static_cast<std::size_t>(linear_limit) + log_sample_count + 1);

    for (std::uint64_t time = 1; time <= linear_limit; ++time) {
        sample_times.push_back(time);
    }

    if (linear_limit < max_time && log_sample_count > 0) {
        const std::uint64_t log_start = linear_limit + 1;

        if (log_start >= max_time || log_sample_count == 1) {
            sample_times.push_back(max_time);
        } else {
            const double log_start_time = std::log(static_cast<double>(log_start));
            const double log_max_time = std::log(static_cast<double>(max_time));

            for (std::uint32_t index = 0; index < log_sample_count; ++index) {
                const double fraction = static_cast<double>(index) /
                                        static_cast<double>(log_sample_count - 1);
                std::uint64_t time = static_cast<std::uint64_t>(
                        std::llround(std::exp(log_start_time + fraction * (log_max_time - log_start_time))));
                if (time < log_start) {
                    time = log_start;
                }
                if (time > max_time) {
                    time = max_time;
                }
                sample_times.push_back(time);
            }
        }
    }

    if (sample_times.empty() || sample_times.back() != max_time) {
        sample_times.push_back(max_time);
    }

    std::sort(sample_times.begin(), sample_times.end());
    sample_times.erase(std::unique(sample_times.begin(), sample_times.end()), sample_times.end());
    return sample_times;
}

static bool file_exists(const std::string &path) {
    std::ifstream stream(path.c_str());
    return stream.good();
}

static std::string join_seeds(const std::vector<std::uint32_t> &seeds) {
    std::ostringstream out;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << seeds[i];
    }
    return out.str();
}

static void print_usage(const char *program) {
    std::cerr
        << "Usage:\n"
        << "  " << program << " m n p [options]\n"
        << "  " << program << " --input STEM --steps N [options]\n\n"
        << "Options:\n"
        << "  --periodic              enable periodic boundary conditions\n"
        << "  -i, --input STEM        read lattice from STEM.edgelist\n"
        << "  --input FILE.qp         read a quasiperiodic lattice (.qp); repeatable\n"
        << "  --p VALUE               bond probability for quasiperiodic input\n"
        << "  -s, --steps N           number of moves\n"
        << "  -o, --output STEM       output file stem\n"
        << "  --linear-cutoff N       record every dt up to this cutoff\n"
        << "  --log-samples N         number of logarithmic sample points\n"
        << "  --lattices N            number of lattices\n"
        << "  --walkers N             number of walkers per lattice\n"
        << "  --seed A [B ...]        random seed(s)\n"
        << "  --gs                    enable directional Gs accumulation\n"
        << "  --gs-bins N             number of Gs histogram bins\n"
        << "  --gs-rmax X             maximum directional displacement\n"
        << "  --gs-lags N             number of lag times for Gs\n"
        << "  --gs-origins N          max origins per lag per walker\n"
        << "  --gs-max-live N         max live snapshots per lag\n"
        << "  --gcc                   restrict walkers to giant connected component\n";
}

static std::uint32_t choose_starting_index(const Graph &graph,
                                            const std::vector<std::uint32_t> &subset) {
    if (!subset.empty()) {
        std::uniform_int_distribution<std::size_t> dist(0, subset.size() - 1);
        return subset[dist(gen)];
    }
    std::uniform_int_distribution<int> initialiser(0, static_cast<int>(graph.size() - 1));
    std::uint32_t starting_index = static_cast<std::uint32_t>(initialiser(gen));
    while (graph[starting_index].neighbor_count() == 0) {
        starting_index = static_cast<std::uint32_t>(initialiser(gen));
    }
    return starting_index;
}

void move_index(Walker &walker, const Graph &lattice,
                const double box_m, const double box_n, const bool periodic) {
    const Vertex &u = lattice[walker.current_index];
    if (u.neighbor_count() == 0) return;
    std::uniform_int_distribution<std::uint32_t> move_dist(0, u.neighbor_count() - 1);
    const std::uint32_t next_index = u.neighbor_indices[move_dist(gen)];
    const Vertex &v = lattice[next_index];
    double dx = v.x - u.x;
    double dy = v.y - u.y;
    if (periodic) {
        if (dx >  box_m / 2) dx -= box_m;
        if (dx < -box_m / 2) dx += box_m;
        if (dy >  box_n / 2) dy -= box_n;
        if (dy < -box_n / 2) dy += box_n;
    }
    walker.dx += dx;
    walker.dy += dy;
    walker.current_index = next_index;
}


int main(const int argc, char **argv) {
    std::uint32_t m = 0;
    std::uint32_t n = 0;
    double p = 0.0;
    std::uint64_t steps = 0;
    bool has_steps = false;
    bool periodic = false;
    std::vector<std::uint32_t> seeds;
    std::string output_stem = "lattice";
    std::string input_stem;
    bool has_input_stem = false;
    std::vector<std::string> qp_files;   // one or more .qp topology files
    bool quasiperiodic = false;
    bool has_p = false;
    std::uint32_t linear_cutoff = 256;
    std::uint32_t log_samples = 400;
    std::uint32_t num_lattices = 1;
    std::uint32_t num_walkers = 1;
    bool gs_enable = false;
    std::uint32_t gs_bins = 300;
    double gs_rmax = 0.0;           // 0 = auto
    std::uint32_t gs_lags = 30;
    std::uint32_t gs_origins_max = 500;
    std::uint32_t gs_max_live = 10;
    bool gcc_only = false;

    auto require_value = [&](int &index, const std::string &option) -> const char * {
        if (index + 1 >= argc) {
            throw std::runtime_error("Missing value for " + option);
        }
        ++index;
        return argv[index];
    };

    std::vector<std::string> positional_args;
    try {
        for (int index = 1; index < argc; ++index) {
            const std::string arg = argv[index];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            }
            if (arg == "--periodic") {
                periodic = true;
            } else if (arg == "-i" || arg == "--input") {
                const std::string value = require_value(index, arg);
                if (value.size() >= 3 && value.substr(value.size() - 3) == ".qp") {
                    quasiperiodic = true;
                    qp_files.push_back(value);
                } else {
                    input_stem = value;
                    has_input_stem = true;
                }
            } else if (arg == "--p") {
                p = std::stod(require_value(index, arg));
                has_p = true;
            } else if (arg == "-s" || arg == "--steps") {
                steps = std::stoull(require_value(index, arg));
                has_steps = true;
            } else if (arg == "-o" || arg == "--output") {
                output_stem = require_value(index, arg);
            } else if (arg == "--linear-cutoff") {
                linear_cutoff = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--log-samples") {
                log_samples = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--lattices") {
                num_lattices = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--walkers") {
                num_walkers = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--seed") {
                while (index + 1 < argc && argv[index + 1][0] != '-') {
                    ++index;
                    seeds.push_back(static_cast<std::uint32_t>(std::stoul(argv[index])));
                }
            } else if (arg == "--gs") {
                gs_enable = true;
            } else if (arg == "--gs-bins") {
                gs_bins = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--gs-rmax") {
                gs_rmax = std::stod(require_value(index, arg));
            } else if (arg == "--gs-lags") {
                gs_lags = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--gs-origins") {
                gs_origins_max = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--gs-max-live") {
                gs_max_live = static_cast<std::uint32_t>(std::stoul(require_value(index, arg)));
            } else if (arg == "--gcc") {
                gcc_only = true;
            } else if (arg == "--config") {
                (void)require_value(index, arg);
            } else if (!arg.empty() && arg[0] == '-') {
                throw std::runtime_error("Unknown option: " + arg);
            } else {
                positional_args.push_back(arg);
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        print_usage(argv[0]);
        return 1;
    }

    if (!has_input_stem && !quasiperiodic) {
        if (positional_args.size() != 3) {
            std::cerr << "Expected positional arguments: m n p" << std::endl;
            print_usage(argv[0]);
            return 1;
        }
        try {
            m = static_cast<std::uint32_t>(std::stoul(positional_args[0]));
            n = static_cast<std::uint32_t>(std::stoul(positional_args[1]));
            p = std::stod(positional_args[2]);
        } catch (const std::exception &e) {
            std::cerr << "Failed to parse positional arguments: " << e.what() << std::endl;
            return 1;
        }
    }

    if (quasiperiodic && gs_enable) {
        std::cerr << "directional Gs not supported for quasiperiodic lattices in this version"
                  << std::endl;
        return 1;
    }
    if (quasiperiodic && !has_steps) {
        std::cerr << "quasiperiodic input requires --steps" << std::endl;
        return 1;
    }
    if (quasiperiodic && !has_p) {
        std::cerr << "quasiperiodic input requires --p" << std::endl;
        return 1;
    }

    if (seeds.empty()) {
        std::random_device rd;
        for (auto i = 0; i < 8; i++) {
            seeds.push_back(rd());
        }
    }

    std::seed_seq seq(seeds.begin(), seeds.end());
    gen.seed(seq);

    if (has_input_stem) {
        if (!file_exists(input_stem + ".edgelist")) {
            std::cerr << "Input file does not exist" << std::endl;
            return 1;
        }
    }

    if (!has_steps) {
        if (has_input_stem) {
            std::cerr << "Nothing to do: --input without --steps" << std::endl;
            return 1;
        }
        const Lattice lattice = square_lattice(m, n, p, periodic, gen);
        write_lattice(lattice, output_stem + ".edgelist");
        return 0;
    }

    if (has_input_stem) {
        num_lattices = 1;
        const Lattice probe = read_lattice(input_stem + ".edgelist");
        m = probe.m;
        n = probe.n;
        p = size(probe.graph) / static_cast<double>(order(probe.graph)) / 2.0;
    }

    std::vector<std::uint64_t> sample_times = build_increment_sample_times(steps, linear_cutoff, log_samples);
    if (sample_times.empty()) {
        std::cerr << "No sample times generated" << std::endl;
        return 1;
    }

    // ── Gs accumulator setup ──
    GsAccumulator *gs_accum = nullptr;
    if (gs_enable) {
        if (gs_rmax <= 0.0) {
            // dmax = max displacement in one direction (full box width)
            gs_rmax = static_cast<double>(std::max(m, n));
        }
        std::vector<std::uint64_t> gs_lag_times = GsAccumulator::select_lag_times(sample_times, gs_lags);
        gs_accum = new GsAccumulator(gs_bins, gs_rmax, gs_lag_times, steps,
                                     gs_origins_max, gs_max_live,
                                     m, n, !periodic);
    }

    std::ofstream output_stream(output_stem + ".dat");
    output_stream << "#<input> m=" << m << "; n=" << n << "; p=" << p << std::endl;
    output_stream << "#<seeds> " << join_seeds(seeds) << std::endl;
    output_stream << "#<lattices> " << num_lattices << std::endl;
    output_stream << "#<walkers_per_lattice> " << num_walkers << std::endl;
    output_stream << "# msd_mode=increment" << std::endl;
    output_stream << "# linear_cutoff=" << linear_cutoff << std::endl;
    output_stream << "# log_samples=" << log_samples << std::endl;
    output_stream << "# sample_points=" << sample_times.size() << std::endl;

    std::vector<Statistic> msd(sample_times.size());

    const auto start = std::chrono::high_resolution_clock::now();

    for (std::uint32_t lat = 0; lat < num_lattices; ++lat) {
        Lattice lattice{};
        if (quasiperiodic) {
            const std::string &qp = qp_files[lat % qp_files.size()];
            lattice = quasiperiodic_lattice(qp, p, gen);
        } else if (has_input_stem) {
            lattice = read_lattice(input_stem + ".edgelist");
        } else {
            lattice = square_lattice(m, n, p, periodic, gen);
        }
        const Graph &graph = lattice.graph;

        if (size(graph) == 0) {
            std::cerr << "lattice " << (lat + 1) << " has no edges, skipping" << std::endl;
            continue;
        }

        std::cerr << "lattice " << (lat + 1) << ": " << order(graph)
                  << " sites, " << size(graph) << " open bonds" << std::endl;

        std::vector<std::uint32_t> gcc_nodes;
        if (gcc_only) {
            auto components = bfs(graph);
            if (!components.empty()) {
                gcc_nodes = components[0];
                std::cerr << "GCC: " << gcc_nodes.size() << " / " << graph.size()
                          << " nodes (" << std::fixed << std::setprecision(1)
                          << 100.0 * gcc_nodes.size() / graph.size() << "%)" << std::endl;
            }
        }

        for (std::uint32_t wk = 0; wk < num_walkers; ++wk) {
            std::cerr << "lattice " << (lat + 1) << "/" << num_lattices
                      << "  walker " << (wk + 1) << "/" << num_walkers << std::endl;

            const std::uint32_t starting_index = choose_starting_index(graph, gcc_nodes);
            Walker w(starting_index);
            const Vertex &start_v = graph[starting_index];

            if (gs_accum) {
                gs_accum->begin_walker(start_v.x, start_v.y, 0, 0);
            }

            std::vector<std::pair<double, double> > checkpoints(sample_times.size());
            std::unordered_map<std::uint64_t, std::vector<std::size_t> > due_samples;
            due_samples.reserve(sample_times.size() * 4);

            for (std::size_t index = 0; index < sample_times.size(); ++index) {
                due_samples[sample_times[index]].push_back(index);
            }

            for (std::uint64_t step = 1; step <= steps; step++) {
                move_index(w, graph,
                           static_cast<double>(lattice.m),
                           static_cast<double>(lattice.n),
                           !quasiperiodic);

                if (gs_accum) {
                    gs_accum->on_timestep(step, w.dx, w.dy);
                }

                auto due_it = due_samples.find(step);
                if (due_it == due_samples.end()) {
                    continue;
                }

                std::vector<std::size_t> due_indices = std::move(due_it->second);
                due_samples.erase(due_it);

                for (const std::size_t index : due_indices) {
                    const std::uint64_t interval = sample_times[index];
                    const double dx = w.dx - checkpoints[index].first;
                    const double dy = w.dy - checkpoints[index].second;
                    msd[index].sample(dx * dx + dy * dy);
                    checkpoints[index].first = w.dx;
                    checkpoints[index].second = w.dy;

                    const std::uint64_t next_due = step + interval;
                    if (next_due <= steps) {
                        due_samples[next_due].push_back(index);
                    }
                }
            }
        }
    }

    const auto end = std::chrono::high_resolution_clock::now();
    const std::chrono::duration<double> elapsed = end - start;

    output_stream << "# dt msd error" << std::endl;
    for (std::size_t index = 0; index < sample_times.size(); ++index) {
        const std::uint64_t interval = sample_times[index];
        char line_buffer[128];
        std::snprintf(line_buffer,
                      sizeof(line_buffer),
                      "%llu %10.5e %10.5e",
                      static_cast<unsigned long long>(interval),
                      msd[index].mean(),
                      msd[index].sem());
        output_stream << line_buffer;
        output_stream << std::endl;
    }

    output_stream << "#<time/s> " << elapsed.count() << std::endl;
    output_stream.close();

    // ── Write Gs results ──
    if (gs_accum) {
        std::vector<std::string> hdr;
        hdr.push_back("#<input> m=" + std::to_string(m) + "; n=" + std::to_string(n) + "; p=" + std::to_string(p));
        hdr.push_back("#<lattices> " + std::to_string(num_lattices));
        hdr.push_back("#<walkers_per_lattice> " + std::to_string(num_walkers));
        hdr.push_back("#<time/s> " + std::to_string(elapsed.count()));
        // Writes output_stem.gs_x.dat and output_stem.gs_y.dat
        gs_accum->write_results(output_stem, hdr);
        delete gs_accum;
    }

    return 0;
}
