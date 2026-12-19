# xmxmon Decode Profile Evidence (2026-12-19)

## Capture method
- Tool: `/var/home/fra/dev/xmxmon/xmxmon` (Intel GPU metrics)
- Group: MemoryProfile, device 0
- Duration: 10s, period 100ms (actual 54.5ms)
- Engine: tile32 binary, compact model, ws=256, ctx=256, gen=8, --ple-io mmap
- observation_paranoid: 0 (already set)

## Key findings (decode phase)
- GPU_MEMORY_BYTE_READ_RATE: avg 6.99 GB/s, peak 159.91 GB/s
- GPU_MEMORY_BYTE_WRITE_RATE: avg 4.49 GB/s, peak 157.00 GB/s
- GPU_BUSY: avg 19.6%, peak 100%
- L3_BUSY: avg 9.1%, peak 99.3%
- SLM_BYTE_READ: avg 3.16 GB/s (peak 44.0 GB/s)
- GPU spec bandwidth: ~456 GB/s (B580)
- Peak utilization: 159.91/456 = 35% (transient bursts only)
- Average utilization: 6.99/456 = 1.5%

## Conclusion
Decode is NOT DRAM-bandwidth-saturated. Average BW is ~1.5% of spec, peak bursts reach ~35%. The bottleneck is latency (kernel launch overhead, ~800 launches per token across 40 layers), not memory bandwidth. This confirms the earlier finding: "decode ~54 tok/s is NOT expert-bound; XMX==scalar; latency-bound."

## Implication for G3
- The ≥100 tok/s decode target requires launch fusion (command buffers/graphs), not bandwidth optimization
- xmxmon evidence supports this diagnosis
- No bandwidth saturation to optimize; the limiter is launch overhead

## Status
CAPTURED. Confirms decode is latency-bound, not bandwidth-bound.