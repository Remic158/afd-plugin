// Two-process one-sided READ probe for CANN's HIXL transfer library.
//
// Question it answers: can two processes on ONE host, with no device NIC
// configuration (no /etc/hccn.conf, no hccn_tool, npu-smi reporting no device
// IP), stand up HIXL engines on the host IP, connect, register MEM_DEVICE
// buffers and issue a one-sided READ that returns correct bytes?
//
// If yes, ConneX's read surface has a real one-sided implementation on this
// accelerator and our "RPC-served read" becomes a fallback rather than the only
// option. If no, the write-up's scoping stands and this records why.
//
// Server: Initialize("<ip>:<port>") so it listens, registers a device buffer
// filled with a known pattern, and waits. It issues nothing -- the point of a
// one-sided read is that the owner does not participate.
// Client: Initialize("<ip>"), Connect, registers its own device buffer, issues
// TransferSync(remote, READ, ...), copies back and verifies every byte.
//
// Build: ./build.sh     Run: ./run_probe.sh

#include <acl/acl.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "hixl/hixl.h"
#include "hixl/hixl_types.h"

namespace {

constexpr uint64_t kPatternOdd = 0x9E3779B97F4A7C15ull;

const char *StatusName(hixl::Status s) {
  switch (s) {
    case hixl::SUCCESS: return "SUCCESS";
    case hixl::PARAM_INVALID: return "PARAM_INVALID";
    case hixl::TIMEOUT: return "TIMEOUT";
    case hixl::NOT_CONNECTED: return "NOT_CONNECTED";
    case hixl::ALREADY_CONNECTED: return "ALREADY_CONNECTED";
    case hixl::NOTIFY_FAILED: return "NOTIFY_FAILED";
    case hixl::UNSUPPORTED: return "UNSUPPORTED";
    case hixl::RESOURCE_EXHAUSTED: return "RESOURCE_EXHAUSTED";
    case hixl::FAILED: return "FAILED";
    default: return "UNKNOWN";
  }
}

#define CHECK_HIXL(expr)                                                        \
  do {                                                                          \
    hixl::Status s_ = (expr);                                                   \
    std::printf("[%s] %-46s -> %u (%s)\n", role, #expr, s_, StatusName(s_));    \
    std::fflush(stdout);                                                        \
    if (s_ != hixl::SUCCESS) return 2;                                          \
  } while (0)

#define CHECK_ACL(expr)                                                         \
  do {                                                                          \
    aclError e_ = (expr);                                                       \
    if (e_ != ACL_SUCCESS) {                                                    \
      std::printf("[%s] %s failed, acl error %d\n", role, #expr, e_);           \
      std::fflush(stdout);                                                      \
      return 3;                                                                 \
    }                                                                           \
  } while (0)

void FillPattern(std::vector<uint8_t> &host, size_t bytes) {
  host.resize(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    host[i] = static_cast<uint8_t>((i * kPatternOdd) >> 56);
  }
}

bool WaitForFile(const std::string &path, int timeout_s) {
  for (int i = 0; i < timeout_s * 10; ++i) {
    std::ifstream f(path);
    if (f.good()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return false;
}

std::string Arg(int argc, char **argv, const std::string &key, const std::string &def) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) return argv[i + 1];
  }
  return def;
}

}  // namespace

int main(int argc, char **argv) {
  const std::string role_s = Arg(argc, argv, "--role", "server");
  const char *role = role_s.c_str();
  const std::string ip = Arg(argc, argv, "--ip", "127.0.0.1");
  const std::string port = Arg(argc, argv, "--port", "40291");
  const int32_t device = std::atoi(Arg(argc, argv, "--device", "0").c_str());
  const size_t bytes = static_cast<size_t>(std::atoll(Arg(argc, argv, "--bytes", "9437184").c_str()));
  const int iters = std::atoi(Arg(argc, argv, "--iters", "5").c_str());
  const std::string handshake = Arg(argc, argv, "--handshake", "/tmp/hixl_probe");
  const bool is_server = (role_s == "server");

  const std::string ready_file = handshake + ".ready";
  const std::string done_file = handshake + ".done";

  std::printf("[%s] device=%d bytes=%zu iters=%d engine=%s\n", role, device, bytes, iters,
              is_server ? (ip + ":" + port).c_str() : ip.c_str());
  std::fflush(stdout);

  // Capability probe first: cheap, and it says whether this library build even
  // claims the client/server path this test uses.
  int32_t cap_cs = -1;
  int32_t cap_auto = -1;
  hixl::Hixl::GetCapability(hixl::CLIENT_SERVER_COMM, cap_cs);
  hixl::Hixl::GetCapability(hixl::AUTO_CONNECT, cap_auto);
  std::printf("[%s] capability CLIENT_SERVER_COMM=%d AUTO_CONNECT=%d\n", role, cap_cs, cap_auto);
  std::fflush(stdout);

  CHECK_ACL(aclInit(nullptr));
  CHECK_ACL(aclrtSetDevice(device));

  void *dev = nullptr;
  CHECK_ACL(aclrtMalloc(&dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

  std::vector<uint8_t> host;
  FillPattern(host, bytes);

  if (is_server) {
    // Owner side: put the pattern on the card, publish the pointer, then sit
    // still. Nothing below this line participates in the transfer.
    CHECK_ACL(aclrtMemcpy(dev, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  } else {
    CHECK_ACL(aclrtMemset(dev, bytes, 0, bytes));
  }

  hixl::Hixl engine;
  const std::string local_engine = is_server ? (ip + ":" + port) : ip;
  std::map<hixl::AscendString, hixl::AscendString> options;
  CHECK_HIXL(engine.Initialize(hixl::AscendString(local_engine.c_str()), options));

  hixl::MemDesc desc{};
  desc.addr = reinterpret_cast<uintptr_t>(dev);
  desc.len = bytes;
  desc.local_only = false;  // must be remotely addressable on the owner side
  hixl::MemHandle handle = nullptr;
  CHECK_HIXL(engine.RegisterMem(desc, hixl::MEM_DEVICE, handle));

  int rc = 0;
  if (is_server) {
    std::ofstream out(ready_file, std::ios::trunc);
    out << (ip + ":" + port) << "\n" << desc.addr << "\n" << bytes << "\n";
    out.close();
    std::printf("[%s] published addr=0x%lx len=%zu, waiting for reader\n", role,
                static_cast<unsigned long>(desc.addr), bytes);
    std::fflush(stdout);
    if (!WaitForFile(done_file, 300)) {
      std::printf("[%s] reader never finished\n", role);
      rc = 4;
    }
  } else {
    if (!WaitForFile(ready_file, 120)) {
      std::printf("[%s] owner never published\n", role);
      return 4;
    }
    std::ifstream in(ready_file);
    std::string remote_engine;
    uintptr_t remote_addr = 0;
    size_t remote_len = 0;
    in >> remote_engine >> remote_addr >> remote_len;
    std::printf("[%s] remote engine=%s addr=0x%lx len=%zu\n", role, remote_engine.c_str(),
                static_cast<unsigned long>(remote_addr), remote_len);
    std::fflush(stdout);

    CHECK_HIXL(engine.Connect(hixl::AscendString(remote_engine.c_str()), 10000));

    const size_t len = bytes < remote_len ? bytes : remote_len;
    std::vector<hixl::TransferOpDesc> ops(1);
    ops[0].local_addr = reinterpret_cast<uintptr_t>(dev);
    ops[0].remote_addr = remote_addr;
    ops[0].len = len;

    double best_gib = 0.0;
    for (int it = 0; it < iters; ++it) {
      const auto t0 = std::chrono::steady_clock::now();
      hixl::Status s = engine.TransferSync(hixl::AscendString(remote_engine.c_str()), hixl::READ, ops, 60000);
      const auto t1 = std::chrono::steady_clock::now();
      const double secs = std::chrono::duration<double>(t1 - t0).count();
      if (s != hixl::SUCCESS) {
        std::printf("[%s] TransferSync(READ) iter %d -> %u (%s)\n", role, it, s, StatusName(s));
        std::fflush(stdout);
        rc = 2;
        break;
      }
      const double gib = (static_cast<double>(len) / (1024.0 * 1024.0 * 1024.0)) / secs;
      if (gib > best_gib) best_gib = gib;
      std::printf("[%s] READ iter %d: %.4f s, %.2f GiB/s\n", role, it, secs, gib);
      std::fflush(stdout);

      if (it == 0) {
        std::vector<uint8_t> back(len, 0);
        CHECK_ACL(aclrtMemcpy(back.data(), len, dev, len, ACL_MEMCPY_DEVICE_TO_HOST));
        size_t bad = 0;
        for (size_t i = 0; i < len; ++i) {
          if (back[i] != host[i]) ++bad;
        }
        std::printf("[%s] VERIFY %s: %zu mismatched bytes of %zu\n", role, bad == 0 ? "PASS" : "FAIL",
                    bad, len);
        std::fflush(stdout);
        if (bad != 0) rc = 5;
      }
    }
    if (rc == 0) {
      std::printf("[%s] RESULT one_sided_read=yes best_gib_per_s=%.2f bytes=%zu\n", role, best_gib, len);
      std::printf("[%s] 27 GiB would take %.2f s at that rate\n", role, 27.0 / best_gib);
    } else {
      std::printf("[%s] RESULT one_sided_read=no rc=%d\n", role, rc);
    }
    std::fflush(stdout);
    std::ofstream out(done_file, std::ios::trunc);
    out << rc << "\n";
  }

  engine.DeregisterMem(handle);
  engine.Finalize();
  aclrtFree(dev);
  aclrtResetDevice(device);
  aclFinalize();
  return rc;
}
