# HIXL one-sided READ probe

One question: **on this box, with no device NIC configuration at all, can one
process read another process's device memory one-sidedly?**

It matters because the write-up's only network-level limitation rests on the
answer. CANN 9.3.0.P253 here ships HIXL with `enum TransferOp { READ, WRITE }`
and `TransferSync(remote_engine, READ, op_descs, timeout)`, but this container
has no `/etc/hccn.conf`, no `hccn_tool`, only `eth0` and `lo` in
`/sys/class/net`, and `npu-smi info -t ip -i 0` answers "This device does not
support querying ip". The hopeful detail is that **a HIXL engine is named by a
host address, not a device IP** (`hixl.h:40`: `local_engine` is
`host_ip:host_port` or `host_ip`), the RDMA settings are *options* rather than
prerequisites, and `MemType` has `MEM_DEVICE`. So two processes on one host may
be able to connect over the host interface and still move device memory.

Nobody knows whether that works, which is why this is a probe and not a feature.

## What it does

`hixl_read_probe.cpp` runs one of two roles.

* **Owner** -- `Initialize("<ip>:<port>")`, which makes it a listening server,
  fills a device buffer with a known pattern, `RegisterMem(..., MEM_DEVICE)`
  with `local_only = false`, publishes its device pointer to a handshake file,
  and then does nothing. It issues no transfer: a one-sided read that needed the
  owner to act would not be one.
* **Reader** -- `Initialize("<ip>")`, `Connect`, registers its own device
  buffer, issues `TransferSync(remote, READ, {local, remote, len})`, copies the
  result back to the host and **compares every byte** against the same pattern.

It prints `GetCapability(CLIENT_SERVER_COMM)` and `AUTO_CONNECT` before anything
else, since a `UNSUPPORTED` there is the cheapest possible answer, and reports
a GiB/s figure so a success can be compared with the 13.35 GiB/s the RPC-over-
HCCL path measured on the same cards.

## Running it

```sh
./build.sh                 # no NPU needed
./run_probe.sh 6 7         # owner on card 6, reader on card 7
./run_probe.sh 6 7 $((432*1024*1024)) 3   # one expert's 48 layers
```

Exit code 0 with `RESULT one_sided_read=yes` and `VERIFY PASS` is the outcome
that changes the paper. Any of `UNSUPPORTED`, a failed `Connect`, or a
`TIMEOUT` on the transfer is the outcome that confirms the write-up's current
scoping, and the status name is printed for every call so the failure point is
unambiguous.

## How to read the result

* **Works** -- one-sided reads are available on this hardware *and* reachable
  without a configured fabric. The limitation section becomes "ConneX has no
  Ascend backend for its read path", a pure software gap, and a real one-sided
  `NPUTransport` becomes buildable against `libcann_hixl.so`.
* **Fails on `Connect` or `UNSUPPORTED`** -- the capability needs the device
  NICs this container does not have. The write-up stands as written, and the
  probe is the evidence for it rather than an inference from a missing file.
* **Transfer returns `SUCCESS` but bytes mismatch** -- do not report success.
  That is the same class of bug as the mover's CUDA-only stream drain, and it
  would be worth more than either clean outcome.
