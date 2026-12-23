#define _CRT_SECURE_NO_WARNINGS
#define FD_SETSIZE 1024   // before winsock2.h: its default serves only 64 sockets
// Graph Cache coordinator process. Owns generation authority (epoch, cache
// generation, graph generation) and routes capture/replay to workers over real
// framed TCP, rejecting stale authority.
// Copyright 2026 Summon Software Labs. Apache License 2.0.

#include "graphcache/canonical.hpp"
#include "graphcache/compatibility.hpp"
#include "graphcache/ids.hpp"
#include "graphcache/protocol.hpp"
#include "graphcache/serialization.hpp"
#include "graphcache/topology.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#define _CRT_SECURE_NO_WARNINGS
#include <winsock2.h>

namespace {

struct Conn {
  std::int64_t sock{-1};
  bool is_worker{false};
  bool is_client{false};
  std::uint64_t worker_id{0};
  std::uint64_t worker_boot{0};
  std::vector<std::uint8_t> buf;
};

struct Entry {
  gc::GraphArtifactId artifact;
  gc::GraphGeneration generation;
  std::uint64_t worker_id{0};
  std::uint64_t worker_boot{0};   // the graph lives in this worker process only
  std::uint64_t cache_gen_at_publish{0};
};

struct PendingCapture {
  std::int64_t client_sock{-1};
  std::uint64_t worker_id{0};
  std::int64_t worker_sock{-1};   // the connection the attempt was sent to
  std::uint64_t request_id{0};
  std::string key;
};

// A replay forwarded to a worker under a coordinator-assigned request id (client
// request ids are only unique per client connection).
struct PendingReplay {
  std::int64_t client_sock{-1};
  std::uint64_t client_request_id{0};
  std::uint64_t worker_id{0};
  std::int64_t worker_sock{-1};
};

struct State {
  gc::CoordinatorEpoch epoch{1};
  gc::CacheGeneration cache_gen{1};
  std::uint64_t graph_gen_counter{1};
  std::uint64_t capture_counter{0};
  std::map<std::uint64_t, std::uint64_t> worker_boot;   // worker_id -> latest boot
  std::set<std::uint64_t> worker_connected;
  std::map<std::uint64_t, std::int64_t> worker_sock;
  std::map<std::string, Entry> graphs;                  // compat key hex -> entry
  std::set<std::string> invalidated;
  std::map<std::uint64_t, PendingCapture> pending;      // capture_attempt -> pending
  std::uint64_t replay_counter{0};
  std::map<std::uint64_t, PendingReplay> pending_replays;  // coordinator replay id -> requester
};

// A peer that does not read makes the send time out with half a frame written.
// Its connection is unusable then: shut it down, and the main loop closes it.
void send_quiet(std::int64_t s, const gc::ProtocolMessage& m) {
  if (s >= 0 && !gc::send_frame(s, m).ok()) shutdown(static_cast<SOCKET>(s), SD_BOTH);
}
void close_quiet(const gc::TcpSocket& sock) { auto r = gc::tcp_close(sock); (void)r; }

void fill_conn(std::map<std::int64_t, Conn>& conns, std::int64_t s) {
  Conn c; c.sock = s; conns[s] = c;
}

} // namespace

int main(int argc, char** argv) {
  std::uint16_t port = argc >= 2 ? static_cast<std::uint16_t>(std::atoi(argv[1])) : 41000;
  auto listener = gc::tcp_listen(port);
  if (!listener.ok()) {
    std::fprintf(stderr, "coordinator: listen failed\n");
    return 2;
  }
  State st;
  std::map<std::int64_t, Conn> conns;
  conns[listener->handle] = [&] { Conn c; c.sock = listener->handle; return c; }();

  std::fprintf(stderr, "coordinator: listening on %u; epoch=%llu cache_gen=%llu\n",
              port, st.epoch.value, st.cache_gen.value);

  auto send_status = [&](std::int64_t sock, gc::ProtocolMessageType type, std::uint64_t request_id,
                         gc::ProtocolStatus status, gc::CoordinatorEpoch epoch,
                         gc::CacheGeneration cg = gc::CacheGeneration()) {
    gc::ProtocolMessage m;
    m.type = type;
    m.request_id = request_id;
    m.epoch = epoch;
    m.cache_gen = cg.valid() ? cg : st.cache_gen;
    m.status = status;
    send_quiet(sock, m);
  };

  // True when `sock` is the current registered connection of worker `wid`.
  auto is_current_worker = [&](const Conn& c, std::int64_t sock, std::uint64_t wid) {
    if (!c.is_worker || c.worker_id != wid) return false;
    auto it = st.worker_sock.find(wid);
    return it != st.worker_sock.end() && it->second == sock;
  };

  // A capture or replay result rejected on authority (sent after an epoch roll
  // or an invalidation) still answers the request waiting on it, so the
  // requester never waits forever. Only the worker it was dispatched to can
  // resolve it.
  auto fail_pending_result = [&](const Conn& c, std::int64_t sock, const gc::ProtocolMessage& m,
                                 gc::ProtocolStatus status) {
    if (m.type == gc::ProtocolMessageType::CaptureResult) {
      auto pit = st.pending.find(m.capture_attempt.value);
      if (pit == st.pending.end() || !is_current_worker(c, sock, pit->second.worker_id)) return;
      send_status(pit->second.client_sock, gc::ProtocolMessageType::LookupResult, pit->second.request_id, status, st.epoch, st.cache_gen);
      st.pending.erase(pit);
    } else if (m.type == gc::ProtocolMessageType::ReplayResult) {
      auto rit = st.pending_replays.find(m.request_id);
      if (rit == st.pending_replays.end() || !is_current_worker(c, sock, rit->second.worker_id)) return;
      send_status(rit->second.client_sock, gc::ProtocolMessageType::ReplayResult, rit->second.client_request_id, status, st.epoch, st.cache_gen);
      st.pending_replays.erase(rit);
    }
  };

  // A graph ends with the worker process that captured it.
  auto lives = [&](const Entry& e) {
    auto it = st.worker_boot.find(e.worker_id);
    return st.worker_sock.count(e.worker_id) != 0 && it != st.worker_boot.end() && it->second == e.worker_boot;
  };

  bool running = true;
  while (running) {
    fd_set fds;
    FD_ZERO(&fds);
    int maxfd = 0;
    for (auto& [s, c] : conns) {
      if (s >= 0) {
        FD_SET(static_cast<SOCKET>(s), &fds);
        if (s > maxfd) maxfd = static_cast<int>(s);
      }
    }
    timeval tv{1, 0};
    int rc = select(maxfd + 1, &fds, nullptr, nullptr, &tv);
    if (rc == SOCKET_ERROR) { break; }
    if (rc == 0) continue;

    // Accept new connections.
    if (FD_ISSET(static_cast<SOCKET>(listener->handle), &fds)) {
      auto acc = gc::tcp_accept(listener.value());
      if (acc.ok() && conns.size() >= FD_SETSIZE) {
        close_quiet(acc.value());   // select() could not watch it: refuse it instead of leaving it waiting
      } else if (acc.ok()) {
        const DWORD send_timeout_ms = 5000;
        setsockopt(static_cast<SOCKET>(acc->handle), SOL_SOCKET, SO_SNDTIMEO,
                   reinterpret_cast<const char*>(&send_timeout_ms), sizeof(send_timeout_ms));
        fill_conn(conns, acc->handle);
        std::fprintf(stderr, "coordinator: accepted connection\n");
      }
    }

    std::vector<std::int64_t> to_close;
    for (auto& [s, c] : conns) {
      if (s == listener->handle) continue;
      if (!FD_ISSET(static_cast<SOCKET>(s), &fds)) continue;
      // Read available bytes.
      std::uint8_t tmp[16384];
      int nb = recv(static_cast<SOCKET>(s), reinterpret_cast<char*>(tmp), sizeof(tmp), 0);
      if (nb == 0 || nb == SOCKET_ERROR) { to_close.push_back(s); continue; }
      c.buf.insert(c.buf.end(), tmp, tmp + nb);

      // Extract complete frames.
      bool progress = true;
      while (progress && c.buf.size() >= 4) {
        std::uint32_t len = static_cast<std::uint32_t>(c.buf[0]) |
                            (static_cast<std::uint32_t>(c.buf[1]) << 8) |
                            (static_cast<std::uint32_t>(c.buf[2]) << 16) |
                            (static_cast<std::uint32_t>(c.buf[3]) << 24);
        if (len == 0) { c.buf.erase(c.buf.begin(), c.buf.begin() + 4); progress = true; continue; }
        if (len > gc::MaxFrameSize) { to_close.push_back(s); progress = false; break; }
        if (c.buf.size() < 4 + len) { progress = false; break; }
        std::vector<std::uint8_t> body(c.buf.begin() + 4, c.buf.begin() + 4 + len);
        c.buf.erase(c.buf.begin(), c.buf.begin() + 4 + len);
        auto msg = gc::decode_message(body);
        if (!msg.ok()) {
          send_status(s, gc::ProtocolMessageType::LookupResult, 0, gc::ProtocolStatus::Malformed, st.epoch);
          continue;
        }
        const auto& m = msg.value();

        auto is_stale_epoch = m.epoch.valid() && m.epoch != st.epoch;
        auto boot_for = [&](std::uint64_t wid) -> std::uint64_t {
          auto it = st.worker_boot.find(wid);
          return it == st.worker_boot.end() ? 0 : it->second;
        };

        if (m.type == gc::ProtocolMessageType::Register) {
          if (is_stale_epoch) {
            send_status(s, gc::ProtocolMessageType::RegisterAck, m.request_id, gc::ProtocolStatus::StaleEpoch, st.epoch);
            continue;
          }
          std::uint64_t wid = m.worker_id.value;
          std::uint64_t boot = m.worker_boot.value;
          // If this worker is currently connected with a different (known) boot, a
          // register with a stale boot is rejected.
          if (st.worker_connected.count(wid) && boot_for(wid) != 0 && boot_for(wid) != boot) {
            send_status(s, gc::ProtocolMessageType::RegisterAck, m.request_id, gc::ProtocolStatus::StaleWorkerBoot, st.epoch);
            continue;
          }
          c.is_worker = true;
          c.worker_id = wid;
          c.worker_boot = boot;
          st.worker_boot[wid] = boot;
          st.worker_connected.insert(wid);
          st.worker_sock[wid] = s;
          std::fprintf(stderr, "coordinator: worker %llu registered boot=%llu\n", wid, boot);
          send_status(s, gc::ProtocolMessageType::RegisterAck, m.request_id, gc::ProtocolStatus::Ok, st.epoch, st.cache_gen);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::Hello) {
          std::fprintf(stderr, "coordinator: Hello from client\n");
          c.is_client = true;
          if (is_stale_epoch) {
            send_status(s, gc::ProtocolMessageType::Welcome, m.request_id, gc::ProtocolStatus::StaleEpoch, st.epoch);
          } else {
            send_status(s, gc::ProtocolMessageType::Welcome, m.request_id, gc::ProtocolStatus::Ok, st.epoch, st.cache_gen);
          }
          continue;
        }

        // Authority checks for all other messages.
        if (is_stale_epoch) {
          send_status(s, m.type == gc::ProtocolMessageType::Lookup ? gc::ProtocolMessageType::LookupResult : (
                      m.type == gc::ProtocolMessageType::ReplayInstruct ? gc::ProtocolMessageType::ReplayResult : gc::ProtocolMessageType::LookupResult),
                      m.request_id, gc::ProtocolStatus::StaleEpoch, st.epoch);
          fail_pending_result(c, s, m, gc::ProtocolStatus::StaleEpoch);
          continue;
        }
        if (m.cache_gen.valid() && m.cache_gen != st.cache_gen) {
          send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::StaleCacheGeneration, st.epoch);
          fail_pending_result(c, s, m, gc::ProtocolStatus::CompletionAfterInvalidation);
          continue;
        }
        if (m.worker_id.valid() && boot_for(m.worker_id.value) != 0 &&
            m.worker_boot.value != 0 && m.worker_boot.value != boot_for(m.worker_id.value)) {
          // A worker-sourced message carrying a stale boot is rejected.
          send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::StaleWorkerBoot, st.epoch);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::Lookup) {
          std::fprintf(stderr, "coordinator: Lookup received\n");
          // Decode descriptor + workload from payload.
          gc::CanonicalReader r(m.payload);
          std::uint16_t tag; std::span<const std::uint8_t> p;
          if (!r.next(tag, p) || tag != 1) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          auto dres = gc::deserialize_descriptor(p);
          if (!dres.ok()) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::Malformed, st.epoch); continue; }
          auto desc = dres.value();
          gc::WorkloadIdentity wl;
          if (!r.next(tag, p) || tag != 2 || !gc::CanonicalReader::decode_str(p, wl.logical_name)) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          if (!r.next(tag, p) || tag != 3) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          { std::uint32_t v; if (!gc::CanonicalReader::decode_u32(p, v)) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; } wl.logical_version = v; }
          if (!r.next(tag, p) || tag != 4) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          if (!gc::CanonicalReader::decode_str(p, wl.namespace_name)) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          if (!r.next(tag, p) || tag != 5) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }
          if (!gc::CanonicalReader::decode_str(p, wl.model_operator_revision)) { send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch); continue; }

          gc::CompatibilityFacts facts;
          facts.workload = wl;
          facts.backend = desc.backend;
          facts.runtime = desc.runtime;
          facts.device = desc.device;
          facts.capture_mode = desc.sync.capture_mode;
          facts.stream_semantics = desc.sync.stream_semantics;
          facts.topology_canonical = gc::canonical_topology(desc.nodes, desc.edges);
          for (const auto& n : desc.nodes) {
            if (n.datatype != gc::Datatype::None) {
              facts.datatypes.push_back(n.datatype);
              facts.layouts.push_back(n.layout);
              if (n.scalar.specialized) facts.scalar = n.scalar;
            }
          }
          facts.dependencies = desc.dependencies;
          facts.model_operator_revision = wl.model_operator_revision;
          facts.policy_generation = wl.policy_generation;
          auto key = gc::GraphCompatibilityKey::build(facts);
          std::string keyhex = key.ok() ? key.value().digest_hex() : std::string();

          auto git = st.graphs.find(keyhex);
          if (git != st.graphs.end() && !st.invalidated.count(keyhex) && lives(git->second)) {
            // Exact hit under current authority.
            gc::ProtocolMessage resp;
            resp.type = gc::ProtocolMessageType::LookupResult;
            resp.request_id = m.request_id;
            resp.epoch = st.epoch;
            resp.cache_gen = st.cache_gen;
            resp.status = gc::ProtocolStatus::Ok;
            resp.graph_gen = git->second.generation;
            gc::CanonicalWriter w;
            w.put_str(1, git->second.artifact.to_string());
            resp.payload = w.take();
            send_quiet(s, resp);
            continue;
          }
          // Miss: dispatch a capture to an available worker.
          if (st.worker_connected.empty()) {
            send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::WorkerUnavailable, st.epoch);
            continue;
          }
          auto wids = st.worker_connected;
          std::uint64_t wid = *wids.begin();
          std::uint64_t cap_attempt = ++st.capture_counter;
          gc::ProtocolMessage inst;
          inst.type = gc::ProtocolMessageType::CaptureInstruct;
          inst.epoch = st.epoch;
          inst.cache_gen = st.cache_gen;
          inst.worker_id = gc::WorkerId(wid);
          inst.worker_boot = gc::WorkerBootId(st.worker_boot[wid]);
          inst.capture_attempt = gc::CaptureAttemptId(cap_attempt);
          gc::CanonicalWriter w;
          std::vector<std::uint8_t> desc_bytes;
          [[maybe_unused]] auto _sd = gc::serialize_descriptor(desc, desc_bytes);
          w.put_bytes(1, desc_bytes);
          w.put_str(2, wl.logical_name);
          w.put_u32(3, wl.logical_version);
          w.put_str(4, wl.namespace_name);
          w.put_str(5, wl.model_operator_revision);
          inst.payload = w.take();
          std::fprintf(stderr, "coordinator: dispatching capture attempt %llu to worker %llu\n", cap_attempt, wid);
          send_quiet(st.worker_sock[wid], inst);
          st.pending[cap_attempt] = PendingCapture{s, wid, st.worker_sock[wid], m.request_id, keyhex};
          continue;
        }

        if (m.type == gc::ProtocolMessageType::CaptureResult) {
          std::fprintf(stderr, "coordinator: CaptureResult attempt=%llu status=%u\n", m.capture_attempt.value, static_cast<unsigned>(m.status));
          std::uint64_t cap_attempt = m.capture_attempt.value;
          auto pit = st.pending.find(cap_attempt);
          if (pit == st.pending.end()) {
            send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::DuplicateCaptureCompletion, st.epoch);
            continue;
          }
          // Only the worker connection the attempt was dispatched to completes it.
          if (!is_current_worker(c, s, pit->second.worker_id)) {
            send_status(s, gc::ProtocolMessageType::LookupResult, m.request_id, gc::ProtocolStatus::StaleCaptureAttempt, st.epoch);
            continue;
          }
          PendingCapture pc = pit->second;
          st.pending.erase(pit);
          if (m.status != gc::ProtocolStatus::Ok) {
            send_status(pc.client_sock, gc::ProtocolMessageType::LookupResult, pc.request_id, gc::ProtocolStatus::CaptureFailed, st.epoch, st.cache_gen);
            continue;
          }
          // Assign a fresh graph generation under the current authority.
          gc::GraphGeneration gen(++st.graph_gen_counter);
          // Decode artifact hex.
          gc::CanonicalReader r(m.payload);
          std::uint16_t tag; std::span<const std::uint8_t> p;
          std::string artifact_hex;
          if (!r.next(tag, p) || tag != 1 || !gc::CanonicalReader::decode_str(p, artifact_hex)) {
            send_status(pc.client_sock, gc::ProtocolMessageType::LookupResult, pc.request_id, gc::ProtocolStatus::CaptureFailed, st.epoch, st.cache_gen);
            continue;
          }
          gc::GraphArtifactId aid;
          // Parse "HHHH:...." into hi/lo.
          std::uint64_t hi = 0, lo = 0;
          std::sscanf(artifact_hex.c_str(), "%16llx:%16llx", &hi, &lo);
          aid = gc::GraphArtifactId(hi, lo);
          // Store graph keyed by the key computed at lookup time; we recompute the key
          // by re-deriving facts from the capture descriptor. For this proof the
          // capture result does not carry the key, so the coordinator stores it by
          // worker's reported key. We retrieve the key stored in pending metadata.
          // (The key is not stored; we rely on the client's key being derivable at
          // replay. To keep authority simple, store the graph under the artifact.)
          st.graphs[std::string("artifact:") + artifact_hex] = Entry{aid, gen, pc.worker_id, c.worker_boot, st.cache_gen.value};
          if (!pc.key.empty()) {
            st.graphs[pc.key] = Entry{aid, gen, pc.worker_id, c.worker_boot, st.cache_gen.value};
            st.invalidated.erase(pc.key);
          }
          st.invalidated.erase(std::string("artifact:") + artifact_hex);
          gc::ProtocolMessage resp;
          resp.type = gc::ProtocolMessageType::LookupResult;
          resp.request_id = pc.request_id;
          resp.epoch = st.epoch;
          resp.cache_gen = st.cache_gen;
          resp.status = gc::ProtocolStatus::Ok;
          resp.graph_gen = gen;
          gc::CanonicalWriter w;
          w.put_str(1, artifact_hex);
          resp.payload = w.take();
          send_quiet(pc.client_sock, resp);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::ReplayInstruct) {
          // Client asks to replay a captured graph.
          gc::CanonicalReader r(m.payload);
          std::uint16_t tag; std::span<const std::uint8_t> p;
          std::string artifact_hex;
          if (!r.next(tag, p) || tag != 1 || !gc::CanonicalReader::decode_str(p, artifact_hex)) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::InvalidRequest, st.epoch);
            continue;
          }
          auto git = st.graphs.find(std::string("artifact:") + artifact_hex);
          if (git == st.graphs.end() || st.invalidated.count(std::string("artifact:") + artifact_hex)) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::StaleGraphGeneration, st.epoch);
            continue;
          }
          if (m.graph_gen.valid() && m.graph_gen != git->second.generation) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::StaleGraphGeneration, st.epoch);
            continue;
          }
          std::uint64_t wid = git->second.worker_id;
          if (st.worker_sock.find(wid) == st.worker_sock.end()) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::WorkerUnavailable, st.epoch);
            continue;
          }
          if (!lives(git->second)) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::StaleWorkerBoot, st.epoch);
            continue;
          }
          gc::ProtocolMessage ri;
          ri.type = gc::ProtocolMessageType::ReplayInstruct;
          ri.request_id = m.request_id;
          ri.epoch = st.epoch;
          ri.cache_gen = st.cache_gen;
          ri.worker_id = gc::WorkerId(wid);
          ri.worker_boot = gc::WorkerBootId(st.worker_boot[wid]);
          ri.graph_gen = git->second.generation;
          ri.replay_attempt = m.replay_attempt;
          // Forward the artifact + input.
          ri.payload = m.payload;
          ri.request_id = ++st.replay_counter;
          st.pending_replays[ri.request_id] = PendingReplay{s, m.request_id, wid, st.worker_sock[wid]};
          send_quiet(st.worker_sock[wid], ri);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::ReplayResult) {
          auto rit = st.pending_replays.find(m.request_id);
          // Only the worker connection the replay was dispatched to answers it.
          if (rit == st.pending_replays.end() || !is_current_worker(c, s, rit->second.worker_id)) {
            send_status(s, gc::ProtocolMessageType::ReplayResult, m.request_id, gc::ProtocolStatus::StaleReplayAttempt, st.epoch);
            continue;
          }
          PendingReplay pr = rit->second;
          st.pending_replays.erase(rit);
          gc::ProtocolMessage resp;
          resp.type = gc::ProtocolMessageType::ReplayResult;
          resp.request_id = pr.client_request_id;
          resp.epoch = st.epoch;
          resp.cache_gen = st.cache_gen;
          resp.status = m.status;
          resp.payload = m.payload;
          send_quiet(pr.client_sock, resp);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::Invalidate) {
          st.cache_gen = gc::CacheGeneration(st.cache_gen.value + 1);
          // Roll the coordinator epoch when the caller requests it (flags bit 0).
          if (m.flags & 0x01u) {
            st.epoch = gc::CoordinatorEpoch(st.epoch.value + 1);
          }
          // Invalidate all graphs (atomic proof uses whole-cache invalidation).
          for (auto& [k, e] : st.graphs) st.invalidated.insert(k);
          gc::ProtocolMessage resp;
          resp.type = gc::ProtocolMessageType::InvalidateAck;
          resp.request_id = m.request_id;
          resp.epoch = st.epoch;
          resp.cache_gen = st.cache_gen;
          resp.status = gc::ProtocolStatus::Ok;
          send_quiet(s, resp);
          continue;
        }

        if (m.type == gc::ProtocolMessageType::Shutdown) { running = false; }
      }
    }

    for (auto s : to_close) {
      auto it = conns.find(s);
      if (it != conns.end()) {
        const Conn& gone = it->second;
        // Only a worker's current connection unregisters it; a connection that
        // a restart already replaced must not mark the restarted worker gone.
        const bool current_worker = is_current_worker(gone, s, gone.worker_id);
        if (current_worker) {
          st.worker_connected.erase(gone.worker_id);
          st.worker_sock.erase(gone.worker_id);
        }
        // Requests waiting on this connection are answered (worker gone) or
        // detached from their requester (requester gone: a capture still
        // publishes, but no reply goes to a dead or reused socket handle), so
        // no requester waits forever.
        for (auto pit = st.pending.begin(); pit != st.pending.end();) {
          if (pit->second.client_sock == s) { pit->second.client_sock = -1; ++pit; continue; }
          if (pit->second.worker_sock == s) {
            send_status(pit->second.client_sock, gc::ProtocolMessageType::LookupResult, pit->second.request_id,
                        gc::ProtocolStatus::WorkerUnavailable, st.epoch, st.cache_gen);
            pit = st.pending.erase(pit);
            continue;
          }
          ++pit;
        }
        for (auto rit = st.pending_replays.begin(); rit != st.pending_replays.end();) {
          if (rit->second.client_sock == s) { rit->second.client_sock = -1; ++rit; continue; }
          if (rit->second.worker_sock == s) {
            send_status(rit->second.client_sock, gc::ProtocolMessageType::ReplayResult, rit->second.client_request_id,
                        gc::ProtocolStatus::WorkerUnavailable, st.epoch, st.cache_gen);
            rit = st.pending_replays.erase(rit);
            continue;
          }
          ++rit;
        }
        conns.erase(it);
      }
      close_quiet(gc::TcpSocket{s});
    }
  }
  return 0;
}