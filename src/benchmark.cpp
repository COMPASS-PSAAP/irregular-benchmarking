#include "benchmark.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sched.h>
#include <zlib.h>

#include <Cabana_Core.hpp>
#include <Kokkos_Core.hpp>

#include "fine.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "pattern.hpp"
#include "sampling.hpp"

namespace {

using cabana_datatype = double;
using DataTypes = Cabana::MemberTypes<cabana_datatype>;
using MemorySpace = Kokkos::HostSpace;
// Monotonic, so a clock step (NTP) cannot land in a timed interval;
// high_resolution_clock is system_clock in libstdc++.
using clock_type = std::chrono::steady_clock;

constexpr int VectorLength = 2;

double msSince(const clock_type::time_point &start) {
    std::chrono::duration<double, std::milli> duration = clock_type::now() - start;
    return duration.count();
}

// for cases where buffer sizes are not divisible by sizeof(cabana_datatype)
int bytes_to_elems(int bytes) {
    constexpr int elem_size = static_cast<int>(sizeof(cabana_datatype));
    return (bytes + elem_size - 1) / elem_size;
}

// Index of the NUMA domain that holds every CPU this rank may run on, or -1 when
// its affinity spans more than one domain (an unbound rank has no single domain).
int boundNumaDomain() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return -1;
    }
    int found = -1;
    for (const auto &entry : std::filesystem::directory_iterator("/sys/devices/system/node")) {
        const std::string dir = entry.path().filename().string();
        if (dir.size() <= 4 || dir.compare(0, 4, "node") != 0 || !std::isdigit(dir[4])) {
            continue;
        }
        std::ifstream file(entry.path() / "cpulist");
        std::string list;
        std::getline(file, list);
        // cpulist looks like "0-55,112-167"; memory-only domains leave it empty.
        bool overlaps = false;
        std::stringstream ranges(list);
        std::string range;
        while (std::getline(ranges, range, ',')) {
            if (range.empty()) {
                continue;
            }
            const std::size_t dash = range.find('-');
            const int lo = std::stoi(range.substr(0, dash));
            const int hi = (dash == std::string::npos) ? lo : std::stoi(range.substr(dash + 1));
            for (int cpu = lo; cpu <= hi && cpu < CPU_SETSIZE; ++cpu) {
                overlaps = overlaps || CPU_ISSET(cpu, &mask);
            }
        }
        if (overlaps) {
            if (found != -1) {
                return -1;
            }
            found = std::stoi(dir.substr(4));
        }
    }
    return found;
}

// The node and NUMA domain of every rank in MPI_COMM_WORLD.
struct RankPlacement {
    std::vector<int> node;   // lowest world rank on that rank's node
    std::vector<int> numa;   // NUMA domain index on its node, -1 if unbound
    int unbound_ranks = 0;   // ranks with no single NUMA domain
};

RankPlacement gatherPlacement(int comm_rank, int comm_size) {
    // Same grouping locality_aware uses for its node-local communicator.
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, comm_rank, MPI_INFO_NULL, &node_comm);
    int node_id = comm_rank;
    MPI_Bcast(&node_id, 1, MPI_INT, 0, node_comm);
    MPI_Comm_free(&node_comm);

    int mine[2] = {node_id, boundNumaDomain()};
    std::vector<int> all(2 * comm_size);
    MPI_Allgather(mine, 2, MPI_INT, all.data(), 2, MPI_INT, MPI_COMM_WORLD);

    RankPlacement placement;
    placement.node.resize(comm_size);
    placement.numa.resize(comm_size);
    for (int r = 0; r < comm_size; ++r) {
        placement.node[r] = all[2 * r];
        placement.numa[r] = all[2 * r + 1];
        if (placement.numa[r] == -1) {
            ++placement.unbound_ranks;
        }
    }
    return placement;
}

// Untimed exchange of 64 B and 128 KiB messages with rank +/- d for each distance
// d, so connections to those ranks are open before any pattern is measured. It
// runs on a duplicate of MPI_COMM_WORLD that is freed afterwards, so nothing
// cached on the communicator carries over into the benchmark.
void runWarmup(warmup_t mode, int comm_rank, int comm_size) {
    std::vector<int> distances;
    if (mode == WARMUP_NEAREST) {
        distances.push_back(1);
        if (comm_size - 1 != 1) {
            distances.push_back(comm_size - 1); // rank - 1
        }
    } else if (mode == WARMUP_ALL) {
        for (int d = 1; d < comm_size; ++d) {
            distances.push_back(d);
        }
    }
    if (distances.empty()) {
        return;
    }

    MPI_Comm comm;
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    constexpr int sizes[2] = {1 << 6, 1 << 17};
    std::vector<char> send_buf(sizes[1], 1), recv_buf(sizes[1]);
    for (int d : distances) {
        const int to = (comm_rank + d) % comm_size;
        const int from = (comm_rank - d + comm_size) % comm_size;
        for (int bytes : sizes) {
            MPI_Request requests[2];
            MPI_Irecv(recv_buf.data(), bytes, MPI_BYTE, from, 0, comm, &requests[0]);
            MPI_Isend(send_buf.data(), bytes, MPI_BYTE, to, 0, comm, &requests[1]);
            MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
        }
    }
    MPI_Comm_free(&comm);
}

// Per-iteration times (--iter-prefix), kept in memory during a sample and written after
// it; ABCG's benchmark_spmv writes the same files. start_s is wall-clock seconds since
// the epoch (system_clock), comparable across nodes and jobs up to the nodes' clock
// offsets, used only to place iterations in time; the durations come from clock_type.
// apply_ms stops before the -b barrier, iter_ms after it (the value the totals sum).
double wallSeconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// Each rank's wall-clock (system_clock) offset from rank 0, so start_s can be compared
// across nodes (scripts/barrier-skew.py). Rank 0 ping-pongs each rank in turn; from the
// round with the smallest round trip, offset = reply time minus the midpoint of rank 0's
// send and receive, good to +/- rtt/2. Collective; rank 0 gets (t, offset, rtt) per rank,
// t being that midpoint in its own clock; the others get nothing.
std::vector<double> measureClockOffsets(int comm_rank, int comm_size) {
    constexpr int rounds = 50;
    constexpr int tag = 4242;
    std::vector<double> table;
    if (comm_rank == 0) {
        table.assign(3 * comm_size, 0.0);
        table[0] = wallSeconds();
        for (int r = 1; r < comm_size; ++r) {
            double best_rtt = 1e30;
            for (int k = 0; k < rounds; ++k) {
                double ping = 0.0;
                double reply = 0.0;
                const double t0 = wallSeconds();
                MPI_Send(&ping, 1, MPI_DOUBLE, r, tag, MPI_COMM_WORLD);
                MPI_Recv(&reply, 1, MPI_DOUBLE, r, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                const double t1 = wallSeconds();
                if (t1 - t0 < best_rtt) {
                    best_rtt = t1 - t0;
                    table[3 * r] = 0.5 * (t0 + t1);
                    table[3 * r + 1] = reply - 0.5 * (t0 + t1);
                    table[3 * r + 2] = best_rtt;
                }
            }
        }
    } else {
        for (int k = 0; k < rounds; ++k) {
            double ping = 0.0;
            MPI_Recv(&ping, 1, MPI_DOUBLE, 0, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            const double reply = wallSeconds();
            MPI_Send(&reply, 1, MPI_DOUBLE, 0, tag, MPI_COMM_WORLD);
        }
    }
    return table;
}

struct IterLog {
    std::vector<double> start_s;
    std::vector<float> apply_ms;
    std::vector<float> iter_ms;
    // --iter-raw only: measureClockOffsets() before and after the loop (rank 0).
    std::vector<double> offsets_before, offsets_after;

    void reserve(int count) {
        start_s.reserve(count);
        apply_ms.reserve(count);
        iter_ms.reserve(count);
    }
    void record(double start, double apply, double iter) {
        start_s.push_back(start);
        apply_ms.push_back(static_cast<float>(apply));
        iter_ms.push_back(static_cast<float>(iter));
    }
};

// A numpy .npy (format 1.0) header for packed little-endian records with these fields.
std::string npyHeader(const std::vector<std::pair<std::string, std::string>> &fields, const std::string &shape) {
    std::string dict = "{'descr': [";
    for (std::size_t i = 0; i < fields.size(); ++i) {
        dict += (i ? ", ('" : "('") + fields[i].first + "', '" + fields[i].second + "')";
    }
    dict += "], 'fortran_order': False, 'shape': " + shape + ", }";
    // magic, version and length take 10 bytes; the header ends with a newline at a
    // multiple of 64.
    dict.append((64 - (10 + dict.size() + 1) % 64) % 64, ' ');
    dict += '\n';
    std::string header("\x93NUMPY\x01\x00", 8);
    header += static_cast<char>(dict.size() & 0xff);
    header += static_cast<char>(dict.size() >> 8);
    return header + dict;
}

template <class T>
void appendBytes(std::string &out, T value) {
    out.append(reinterpret_cast<const char *>(&value), sizeof(T));
}

// One gzip member; members written one after another read back as one gzip stream.
std::string gzipBytes(const std::string &in) {
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY);
    std::string out(deflateBound(&zs, in.size()), '\0');
    zs.next_in = reinterpret_cast<Bytef *>(const_cast<char *>(in.data()));
    zs.avail_in = in.size();
    zs.next_out = reinterpret_cast<Bytef *>(&out[0]);
    zs.avail_out = out.size();
    const int status = deflate(&zs, Z_FINISH);
    out.resize(zs.total_out);
    deflateEnd(&zs);
    if (status != Z_STREAM_END) {
        printf("iter file: gzip failed (zlib status %d)\n", status);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return out;
}

// Writes PREFIX_NAME_sSAMPLE.iter.npy[.gz]: one row per gather (window rows first),
// reduced over ranks, from rank 0. With --iter-raw, also PREFIX_NAME_sSAMPLE.raw.npy[.gz]:
// every rank's rows, shape (ranks, gathers), each rank's block (gzip member when
// compressed) sent to rank 0 in rank order, and the clock offsets. Collective.
void writeIterFiles(const std::string &name, int sample, const IterLog &log, int comm_rank, int comm_size) {
    const int count = static_cast<int>(log.iter_ms.size());
    const std::string base = iter_prefix + "_" + name + "_s" + std::to_string(sample);
    const std::string ext = iter_compressed ? ".npy.gz" : ".npy";

    // slowest_rank has the largest apply time. iter_min_rank has the smallest
    // barrier-to-barrier time: a rank delayed outside apply() (between gathers, before its
    // timer starts) arrives at the barrier last and waits least, so it is the one the
    // others waited for even though its own apply looks normal.
    struct FloatInt {
        float value;
        int rank;
    };
    std::vector<FloatInt> local_apply(count), max_loc(count), local_iter(count), min_loc(count);
    std::vector<double> local_sum(log.apply_ms.begin(), log.apply_ms.end()), sum(count);
    std::vector<float> apply_min(count), iter_max(count);
    for (int i = 0; i < count; ++i) {
        local_apply[i] = {log.apply_ms[i], comm_rank};
        local_iter[i] = {log.iter_ms[i], comm_rank};
    }
    MPI_Reduce(local_apply.data(), max_loc.data(), count, MPI_FLOAT_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_iter.data(), min_loc.data(), count, MPI_FLOAT_INT, MPI_MINLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(log.apply_ms.data(), apply_min.data(), count, MPI_FLOAT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_sum.data(), sum.data(), count, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(log.iter_ms.data(), iter_max.data(), count, MPI_FLOAT, MPI_MAX, 0, MPI_COMM_WORLD);

    if (comm_rank == 0) {
        std::string out = npyHeader({{"start_s", "<f8"}, {"apply_max_ms", "<f4"}, {"apply_min_ms", "<f4"},
                                     {"apply_mean_ms", "<f4"}, {"slowest_rank", "<i4"},
                                     {"iter_max_ms", "<f4"}, {"iter_min_ms", "<f4"}, {"iter_min_rank", "<i4"}},
                                    "(" + std::to_string(count) + ",)");
        for (int i = 0; i < count; ++i) {
            appendBytes(out, log.start_s[i]);
            appendBytes(out, max_loc[i].value);
            appendBytes(out, apply_min[i]);
            appendBytes(out, static_cast<float>(sum[i] / comm_size));
            appendBytes(out, static_cast<std::int32_t>(max_loc[i].rank));
            appendBytes(out, iter_max[i]);
            appendBytes(out, min_loc[i].value);
            appendBytes(out, static_cast<std::int32_t>(min_loc[i].rank));
        }
        if (iter_compressed) {
            out = gzipBytes(out);
        }
        const std::string path = base + ".iter" + ext;
        FILE *file = fopen(path.c_str(), "wb");
        if (!file || fwrite(out.data(), 1, out.size(), file) != out.size() || fclose(file) != 0) {
            printf("iter file: cannot write %s\n", path.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    if (!iter_raw) {
        return;
    }
    const std::string header = npyHeader({{"start_s", "<f8"}, {"apply_ms", "<f4"}, {"iter_ms", "<f4"}},
                                         "(" + std::to_string(comm_size) + ", " + std::to_string(count) + ")");
    std::string block = comm_rank == 0 ? header : "";
    for (int i = 0; i < count; ++i) {
        appendBytes(block, log.start_s[i]);
        appendBytes(block, log.apply_ms[i]);
        appendBytes(block, log.iter_ms[i]);
    }
    if (iter_compressed) {
        block = gzipBytes(block);
    }
    // Rank 0 writes the file, taking each rank's block in rank order. Collective MPI-IO
    // (MPI_File_write_at_all) took about 10 minutes for 14-26 MB on dane's NFS workspace,
    // from its file locking; this is the same plain write the reduced file uses.
    constexpr int tag = 4243;
    const std::string path = base + ".raw" + ext;
    if (comm_rank != 0) {
        long long size = static_cast<long long>(block.size());
        MPI_Send(&size, 1, MPI_LONG_LONG, 0, tag, MPI_COMM_WORLD);
        MPI_Send(block.data(), static_cast<int>(block.size()), MPI_BYTE, 0, tag, MPI_COMM_WORLD);
    } else {
        FILE *file = fopen(path.c_str(), "wb");
        bool ok = file && fwrite(block.data(), 1, block.size(), file) == block.size();
        for (int r = 1; r < comm_size; ++r) {
            long long size = 0;
            MPI_Recv(&size, 1, MPI_LONG_LONG, r, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            block.resize(static_cast<std::size_t>(size));
            MPI_Recv(&block[0], static_cast<int>(size), MPI_BYTE, r, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            ok = ok && fwrite(block.data(), 1, block.size(), file) == block.size();
        }
        if (!ok || fclose(file) != 0) {
            printf("iter file: cannot write %s\n", path.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // With --iter-raw: PREFIX_NAME_sSAMPLE.offsets.npy[.gz], one row per rank, the clock
    // offsets measured before and after the loop.
    if (comm_rank != 0) {
        return;
    }
    std::string out = npyHeader({{"t_before_s", "<f8"}, {"offset_before_s", "<f8"}, {"rtt_before_s", "<f8"},
                                 {"t_after_s", "<f8"}, {"offset_after_s", "<f8"}, {"rtt_after_s", "<f8"}},
                                "(" + std::to_string(comm_size) + ",)");
    for (int r = 0; r < comm_size; ++r) {
        for (int c = 0; c < 3; ++c) {
            appendBytes(out, log.offsets_before[3 * r + c]);
        }
        for (int c = 0; c < 3; ++c) {
            appendBytes(out, log.offsets_after[3 * r + c]);
        }
    }
    if (iter_compressed) {
        out = gzipBytes(out);
    }
    const std::string offsets_path = base + ".offsets" + ext;
    FILE *offsets_file = fopen(offsets_path.c_str(), "wb");
    if (!offsets_file || fwrite(out.data(), 1, out.size(), offsets_file) != out.size() || fclose(offsets_file) != 0) {
        printf("iter file: cannot write %s\n", offsets_path.c_str());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// --per-iter: after the sample (outside every timed interval), rank 0 prints one line
// per gather, "per_iter PATTERN SAMPLE RANK GATHER PHASE APPLY_MS ITER_MS", for itself
// under "zero" and for every rank, in rank order, under "all". GATHER counts from 0,
// window first. The lines do not start with "(" so summary-row parsers skip them.
void printPerIter(const std::string &name, int sample, const std::vector<double> &apply_ms,
                  const std::vector<double> &iter_ms, int comm_rank, int comm_size) {
    const int count = nwindow + ntimed;
    const int nranks = per_iter == "all" ? comm_size : 1;
    std::vector<double> all_apply, all_iter;
    if (per_iter == "all") {
        if (comm_rank == 0) {
            all_apply.resize(static_cast<std::size_t>(count) * comm_size);
            all_iter.resize(static_cast<std::size_t>(count) * comm_size);
        }
        MPI_Gather(apply_ms.data(), count, MPI_DOUBLE, all_apply.data(), count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gather(iter_ms.data(), count, MPI_DOUBLE, all_iter.data(), count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else if (comm_rank == 0) {
        all_apply = apply_ms;
        all_iter = iter_ms;
    }
    if (comm_rank != 0) {
        return;
    }
    static bool header_printed = false;
    if (!header_printed) {
        printf("per_iter pattern sample rank gather phase apply_ms iter_ms\n");
        header_printed = true;
    }
    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < count; ++i) {
            const std::size_t k = static_cast<std::size_t>(r) * count + i;
            printf("per_iter %s %d %d %d %s %.6f %.6f\n", name.c_str(), sample, r, i,
                   i < nwindow ? "window" : "timed", all_apply[k], all_iter[k]);
        }
    }
    fflush(stdout);
}

struct SampleTimings {
    double halo = -1.0;
    double resize = -1.0;
    double gather = -1.0;
    double apply = -1.0;
    double window = -1.0; // first k applies: startup + q*k
    double timed = -1.0;  // next n applies: q*n
    // The same two totals stopped before the -b barrier: this rank's apply alone.
    double window_apply = -1.0;
    double timed_apply = -1.0;
    double nosy_count = 0.0;
    IterLog iters; // filled only under --iter-prefix
    // --per-iter: this rank's time of every gather, apply alone and through the -b
    // barrier; filled on rank 0 under "zero", on every rank under "all".
    std::vector<double> per_iter_apply_ms;
    std::vector<double> per_iter_ms;
};

// Copied and adapted from
// https://github.com/ECP-copa/Cabana/wiki/2-Programming-Guide
//
// BuildType selects Cabana::Export/Import, CommSpace the MPI-Advance or plain
// MPI backend.
template <class BuildType, class CommSpace>
SampleTimings runSample(int num_tuple,
                        const Kokkos::View<int *, MemorySpace> &export_ids,
                        const Kokkos::View<int *, MemorySpace> &export_ranks) {
    SampleTimings timings;

    auto start = clock_type::now();
    Cabana::Halo<MemorySpace, BuildType, CommSpace> halo(MPI_COMM_WORLD, num_tuple, export_ids, export_ranks);
    timings.halo = msSince(start);

    start = clock_type::now();
    Cabana::AoSoA<DataTypes, MemorySpace, VectorLength> aosoa("my_aosoa", halo.numLocal() + halo.numGhost());
    auto slice_ranks = Cabana::slice<0>(aosoa);
    for (int i = 0; i < num_tuple; ++i) {
        slice_ranks(i) = i;
    }
    timings.resize = msSince(start);

    start = clock_type::now();
    auto gather = Cabana::createGather(halo, aosoa, 1.0);
    timings.gather = msSince(start);

    timings.window = 0.0;
    timings.timed = 0.0;
    timings.window_apply = 0.0;
    timings.timed_apply = 0.0;
    const bool record = !iter_prefix.empty();
    int comm_rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &comm_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (record) {
        timings.iters.reserve(nwindow + ntimed);
    }
    const bool per_iter_record = per_iter == "all" || (per_iter == "zero" && comm_rank == 0);
    if (per_iter_record) {
        timings.per_iter_apply_ms.reserve(nwindow + ntimed);
        timings.per_iter_ms.reserve(nwindow + ntimed);
    }
    if (record && iter_raw) {
        timings.iters.offsets_before = measureClockOffsets(comm_rank, comm_size);
    }
    // Halo and gather setup leave ranks out of step; start the first gather together.
    if (barrier) {
        MPI_Barrier(MPI_COMM_WORLD);
    }
    for (int i = 0; i < nwindow + ntimed; i++) {
        if (nosy_percent > 0 && (std::rand() % 100) < nosy_percent) {
            std::this_thread::sleep_for(std::chrono::milliseconds(nosy_time_ms));
            timings.nosy_count += 1.0;
        }
        const double wall = record ? wallSeconds() : 0.0;
        start = clock_type::now();
        gather.apply();
        double apply_only = msSince(start);
        if (barrier) {
            MPI_Barrier(MPI_COMM_WORLD);
        }
        double elapsed = msSince(start);
        // The backend pays lazy setup in the first few applies, so they are totalled apart.
        if (i < nwindow) {
            timings.window += elapsed;
            timings.window_apply += apply_only;
        } else {
            timings.timed += elapsed;
            timings.timed_apply += apply_only;
        }
        if (record) {
            timings.iters.record(wall, apply_only, elapsed);
        }
        if (per_iter_record) {
            timings.per_iter_apply_ms.push_back(apply_only);
            timings.per_iter_ms.push_back(elapsed);
        }
    }
    if (record && iter_raw) {
        timings.iters.offsets_after = measureClockOffsets(comm_rank, comm_size);
    }
    timings.apply = timings.window + timings.timed;

    return timings;
}

// Ghost values from one gather, split into the halo's own per-neighbor blocks.
struct GhostBlocks {
    std::vector<int> ranks;                  // source rank of each block, in plan order
    std::vector<std::vector<double>> values; // ghosts received from that rank
};

// One gather on a fresh halo. Local values encode (rank, index) so every ghost
// identifies which rank sent it.
template <class BuildType, class CommSpace>
GhostBlocks gatherGhosts(int num_tuple,
                         const Kokkos::View<int *, MemorySpace> &export_ids,
                         const Kokkos::View<int *, MemorySpace> &export_ranks,
                         int comm_rank) {
    Cabana::Halo<MemorySpace, BuildType, CommSpace> halo(MPI_COMM_WORLD, num_tuple, export_ids, export_ranks);
    Cabana::AoSoA<DataTypes, MemorySpace, VectorLength> aosoa("verify_aosoa", halo.numLocal() + halo.numGhost());
    auto values = Cabana::slice<0>(aosoa);
    for (std::size_t i = 0; i < halo.numLocal(); ++i) {
        values(i) = comm_rank * 1.0e7 + i;
    }
    for (std::size_t i = halo.numLocal(); i < halo.numLocal() + halo.numGhost(); ++i) {
        values(i) = -1.0;
    }
    auto gather = Cabana::createGather(halo, aosoa, 1.0);
    gather.apply();

    GhostBlocks blocks;
    std::size_t g = halo.numLocal();
    for (int n = 0; n < halo.numNeighbor(); ++n) {
        if (halo.numImport(n) == 0) {
            continue;
        }
        blocks.ranks.push_back(halo.neighborRank(n));
        blocks.values.emplace_back();
        for (std::size_t k = 0; k < halo.numImport(n); ++k) {
            blocks.values.back().push_back(values(g++));
        }
    }
    return blocks;
}

// Ghosts in a block that did not come from the rank the plan assigns to it.
int misplacedGhosts(const GhostBlocks &blocks) {
    int misplaced = 0;
    for (std::size_t b = 0; b < blocks.ranks.size(); ++b) {
        for (double v : blocks.values[b]) {
            if (static_cast<int>(v / 1.0e7) != blocks.ranks[b]) {
                ++misplaced;
            }
        }
    }
    return misplaced;
}

// Check MPI-Advance's gather against plain MPI's for the same export lists:
// every ghost must sit in the block of the rank that sent it, and each sender's
// block must hold the same values in the same order as plain MPI's. The order
// of the blocks themselves is plan-defined and reported for information only.
template <class BuildType>
void verifySample(const std::string &name, int num_tuple,
                  const Kokkos::View<int *, MemorySpace> &export_ids,
                  const Kokkos::View<int *, MemorySpace> &export_ranks,
                  int comm_rank, int comm_size) {
    auto expected = gatherGhosts<BuildType, Cabana::Mpi>(num_tuple, export_ids, export_ranks, comm_rank);
    auto actual = gatherGhosts<BuildType, Cabana::LocalityAware>(num_tuple, export_ids, export_ranks, comm_rank);

    std::map<int, std::vector<double>> expected_by_rank, actual_by_rank;
    for (std::size_t b = 0; b < expected.ranks.size(); ++b) {
        expected_by_rank[expected.ranks[b]] = expected.values[b];
    }
    for (std::size_t b = 0; b < actual.ranks.size(); ++b) {
        actual_by_rank[actual.ranks[b]] = actual.values[b];
    }

    // {misplaced (MPI), misplaced (MPI-Advance), per-sender data differs, block order differs}
    int bad[4] = {misplacedGhosts(expected) > 0 ? 1 : 0,
                  misplacedGhosts(actual) > 0 ? 1 : 0,
                  expected_by_rank != actual_by_rank ? 1 : 0,
                  expected.ranks != actual.ranks ? 1 : 0};
    int total_bad[4];
    MPI_Reduce(bad, total_bad, 4, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (comm_rank == 0) {
        bool pass = total_bad[0] == 0 && total_bad[1] == 0 && total_bad[2] == 0;
        printf("(%s)  verify: %s (ranks with misplaced ghosts: MPI %d, MPI-Advance %d; "
               "ranks whose per-sender data differs: %d; ranks with different block order: %d; of %d)\n",
               name.c_str(), pass ? "PASS" : "FAIL", total_bad[0], total_bad[1], total_bad[2],
               total_bad[3], comm_size);
        fflush(stdout);
    }
}

// One sample's halo lists, plus the partner rank and size in bytes of each message.
struct SampleLists {
    int num_tuple = 0;            // elements each rank owns
    std::vector<int> ids, ranks;  // one entry per element in the halo's lists
    std::vector<int> partners;    // one entry per message
    std::vector<int> partner_bytes;
    int drawn_neighbors = 0;      // reported as nneighbors
};

// Draws one sample from a JSON pattern's distributions.
SampleLists sampledLists(Pattern &pattern, int comm_rank, int comm_size) {
    std::vector<int> neighbors_data;
    std::vector<int> neighbors;
    std::vector<int> neighbors_bytes;
    std::set<int> seen_neighbors;

    int nneighborsV = sample_from_map(pattern.comm_partners);

    neighbors_data.reserve(nneighborsV);
    neighbors.reserve(nneighborsV);
    int numberOfmessages = nneighborsV;

    // How many distinct ranks the offset distribution can actually reach.
    // Computed with the same expression used in the loop below so the two
    // agree, and only when the flag is on so the default path is untouched.
    int reachable_targets = 0;
    if (distinct_neighbors) {
        std::set<int> reachable;
        for (const auto &entry : pattern.dist_to_neighbors[nneighborsV]) {
            reachable.insert((entry.first + comm_rank + comm_size) % comm_size);
        }
        reachable_targets = static_cast<int>(reachable.size());
    }

    for (int i = 0; i < numberOfmessages; ++i) {
        int data_sentV = pattern.spread_sizes ? sample_interpolated(pattern.size_edges, pattern.size_counts)
                                              : sample_from_map(pattern.buffer_size);
        int n_export = bytes_to_elems(data_sentV);

        // Drawing with replacement lets a rank pick the same partner twice,
        // so its realised partner count falls short of nneighborsV. With
        // --distinct-neighbors we redraw instead, but only while the
        // distribution still has an unused target, so this cannot spin.
        const bool avoid_duplicates =
            distinct_neighbors
            && static_cast<int>(seen_neighbors.size()) < reachable_targets;

        int node = -1;
        do {
            int distanceToN = sample_from_map(pattern.dist_to_neighbors[nneighborsV]);
            node = (distanceToN + comm_rank + comm_size) % comm_size;
        } while (avoid_duplicates && seen_neighbors.count(node) > 0);

        seen_neighbors.insert(node);
        neighbors.push_back(node);
        neighbors_data.push_back(n_export);
        neighbors_bytes.push_back(data_sentV);
    }

    SampleLists lists;
    lists.num_tuple = bytes_to_elems(data_sent_max);
    for (std::size_t m = 0; m < neighbors.size(); ++m) {
        for (int i = 0; i < neighbors_data[m]; ++i) {
            lists.ids.push_back(i);
            lists.ranks.push_back(neighbors[m]);
        }
    }
    lists.partners = neighbors;
    lists.partner_bytes = neighbors_bytes;
    lists.drawn_neighbors = nneighborsV;
    return lists;
}

// This rank's recorded sends (EXPORT) or receives (IMPORT) from its own Vernier
// records, each with its recorded partner (fine_messages). With IMPORT a rank's
// ids index the owner's elements, so every rank holds as many elements as the
// largest message on any rank.
SampleLists fineLists(const FinePattern &pattern, halo_t type) {
    const std::vector<std::pair<int, int>> messages = fine_messages(pattern, type);
    int local_max = 0;
    for (const auto &[partner, bytes] : messages) {
        local_max = std::max(local_max, bytes_to_elems(bytes));
    }

    SampleLists lists;
    MPI_Allreduce(&local_max, &lists.num_tuple, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    for (const auto &[partner, bytes] : messages) {
        for (int i = 0; i < bytes_to_elems(bytes); ++i) {
            lists.ids.push_back(i);
            lists.ranks.push_back(partner);
        }
        lists.partners.push_back(partner);
        lists.partner_bytes.push_back(bytes);
    }
    lists.drawn_neighbors = static_cast<int>(messages.size());
    return lists;
}

// The matrix's SpMV halo, the same for every sample: one double per x entry.
// For IMPORT the lists name what this rank receives, so the per-message rows
// then describe incoming messages.
SampleLists matrixLists(halo_t type) {
    SampleLists lists;
    lists.num_tuple = matrix_halo.local_cols;
    lists.ids = (type == EXPORT) ? matrix_halo.export_ids : matrix_halo.import_ids;
    lists.ranks = (type == EXPORT) ? matrix_halo.export_ranks : matrix_halo.import_ranks;
    // Both lists are grouped by partner rank, so each run of one rank is one message.
    for (std::size_t i = 0; i < lists.ranks.size(); ++i) {
        if (i == 0 || lists.ranks[i] != lists.ranks[i - 1]) {
            lists.partners.push_back(lists.ranks[i]);
            lists.partner_bytes.push_back(0);
        }
        lists.partner_bytes.back() += static_cast<int>(sizeof(cabana_datatype));
    }
    lists.drawn_neighbors = static_cast<int>(lists.partners.size());
    return lists;
}

} // namespace

void run_benchmark() {
    int comm_rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &comm_rank);
    int comm_size = -1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    runWarmup(warmup_mode, comm_rank, comm_size);

    const RankPlacement placement = gatherPlacement(comm_rank, comm_size);
    const bool numa_known = placement.unbound_ranks == 0;
    if (comm_rank == 0 && !numa_known) {
        printf("NUMA split unavailable: %d of %d ranks are not bound within one NUMA domain\n",
               placement.unbound_ranks, comm_size);
        fflush(stdout);
    }

    std::vector<std::string> names = selected_patterns;
    if (names.empty()) {
        if (matrix_input) {
            names.push_back(matrix_halo.name);
        } else if (fine_input) {
            names.push_back(fine_pattern.name);
        } else {
            for (const auto &[name, pattern] : patterns) {
                names.push_back(name);
            }
        }
    }

    for (const std::string &name : names) {
        for (int sample_iter = 0; sample_iter < nsamples; sample_iter++) {
            const SampleLists lists = matrix_input ? matrixLists(halo_type)
                                      : fine_input ? fineLists(fine_pattern, halo_type)
                                                   : sampledLists(patterns.at(name), comm_rank, comm_size);
            const int nneighborsV = lists.drawn_neighbors;
            const int numberOfmessages = static_cast<int>(lists.partners.size());
            long total_bytes = 0;
            for (int bytes : lists.partner_bytes) {
                total_bytes += bytes;
            }

            // Where each message goes relative to this rank; a self-send counts as local.
            double on_node_msgs = 0, off_node_msgs = 0, on_node_bytes = 0, off_node_bytes = 0;
            double in_numa_bytes = 0, out_numa_bytes = 0;
            for (std::size_t i = 0; i < lists.partners.size(); ++i) {
                const int partner = lists.partners[i];
                const bool same_node = placement.node[partner] == placement.node[comm_rank];
                if (same_node) {
                    on_node_msgs += 1;
                    on_node_bytes += lists.partner_bytes[i];
                } else {
                    off_node_msgs += 1;
                    off_node_bytes += lists.partner_bytes[i];
                }
                if (same_node && placement.numa[partner] == placement.numa[comm_rank]) {
                    in_numa_bytes += lists.partner_bytes[i];
                } else {
                    out_numa_bytes += lists.partner_bytes[i];
                }
            }

            const int num_tuple = lists.num_tuple;
            const int total_export = static_cast<int>(lists.ids.size());
            Kokkos::View<int *, MemorySpace> export_ranks("export_ranks", total_export);
            Kokkos::View<int *, MemorySpace> export_ids("export_ids", total_export);
            for (int i = 0; i < total_export; ++i) {
                export_ids(i) = lists.ids[i];
                export_ranks(i) = lists.ranks[i];
            }

            auto TIME_START_HALO = clock_type::now();

            MPI_Barrier(MPI_COMM_WORLD);
            SampleTimings timings;
            if (comm_type == MPIADVANCE) {
                if (halo_type == EXPORT) {
                    timings = runSample<Cabana::Export, Cabana::LocalityAware>(num_tuple, export_ids, export_ranks);
                } else {
                    timings = runSample<Cabana::Import, Cabana::LocalityAware>(num_tuple, export_ids, export_ranks);
                }
            } else {
                if (halo_type == EXPORT) {
                    timings = runSample<Cabana::Export, Cabana::Mpi>(num_tuple, export_ids, export_ranks);
                } else {
                    timings = runSample<Cabana::Import, Cabana::Mpi>(num_tuple, export_ids, export_ranks);
                }
            }

            double halo_gather = msSince(TIME_START_HALO);

            constexpr int DATA_SIZE = 19;
            double local_vals[DATA_SIZE] = {
                timings.halo,
                timings.resize,
                timings.gather,
                timings.apply,
                halo_gather,
                (double)nneighborsV,
                (double)total_bytes,
                (double)numberOfmessages,
                timings.nosy_count,
                timings.window,
                timings.timed,
                timings.window_apply,
                timings.timed_apply,
                on_node_msgs,
                off_node_msgs,
                on_node_bytes,
                off_node_bytes,
                in_numa_bytes,
                out_numa_bytes
            };

            double min_vals[DATA_SIZE];
            double max_vals[DATA_SIZE];
            double sum_vals[DATA_SIZE];

            // Perform reductions
            MPI_Reduce(local_vals, min_vals, DATA_SIZE, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
            MPI_Reduce(local_vals, max_vals, DATA_SIZE, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            MPI_Reduce(local_vals, sum_vals, DATA_SIZE, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

            if (comm_rank == 0) {
                const char *labels[DATA_SIZE] = {
                    "haloTime",
                    "resizeTime",
                    "gatherTime",
                    "apply",
                    "halo_gather_time",
                    "nneighbors",
                    "data_sent",
                    "numberOfmessages",
                    "NoseNeighbors",
                    "startupWindow",
                    "timedTotal",
                    "windowApplyOnly",
                    "timedApplyOnly",
                    "onNodeNeighbors",
                    "offNodeNeighbors",
                    "onNodeBytes",
                    "offNodeBytes",
                    "inNumaBytes",
                    "outNumaBytes"
                };
                constexpr int FIRST_NUMA_ROW = 17;

                printf("%-20s %-12s %-12s %-12s\n", "Metric", "Min", "Max", "Average");
                printf("------------------------------------------------------------\n");

                for (int i = 0; i < DATA_SIZE; ++i) {
                    if (i >= FIRST_NUMA_ROW && !numa_known) {
                        continue;
                    }
                    double avg = sum_vals[i] / comm_size;
                    printf("(%s)  %-20s %-.6f     %-.6f     %-.6f\n", name.c_str(), labels[i], min_vals[i], max_vals[i], avg);
                }
                printf("------------------------------------------------------------\n");
                if (calc_budget_s > 0) {
                    // Max over ranks, the time the application pays. All times are in ms.
                    double y = max_vals[9];
                    double x = max_vals[10];
                    double q = x / ntimed;
                    double startup = y - nwindow * q;
                    double n_budget = std::floor((calc_budget_s * 1000.0 - startup) / q - nwindow);
                    printf("(%s)  calc: q %.6f ms  startup %.6f ms  n %.0f  (budget %g s, k %d)\n",
                           name.c_str(), q, startup, n_budget, calc_budget_s, nwindow);
                }
                fflush(stdout);
            }
            if (!per_iter.empty()) {
                printPerIter(name, sample_iter, timings.per_iter_apply_ms, timings.per_iter_ms, comm_rank, comm_size);
            }
            if (!iter_prefix.empty()) {
                // Rank 0 writes every file, so its elapsed time is the whole cost; printed so
                // a run shows what recording costs between runs.
                const auto write_start = clock_type::now();
                writeIterFiles(name, sample_iter, timings.iters, comm_rank, comm_size);
                if (comm_rank == 0) {
                    printf("-iter write (s): %.3f\n", msSince(write_start) / 1000.0);
                    fflush(stdout);
                }
            }
            if (comm_type == MPIADVANCE) {
                if (verify) {
                    if (halo_type == EXPORT) {
                        verifySample<Cabana::Export>(name, num_tuple, export_ids, export_ranks, comm_rank, comm_size);
                    } else {
                        verifySample<Cabana::Import>(name, num_tuple, export_ids, export_ranks, comm_rank, comm_size);
                    }
                }
            }
        }
    }
}
