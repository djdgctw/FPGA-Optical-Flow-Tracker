# FPGA Optical Flow Tracker

An FPGA accelerator for sparse pyramidal Lucas–Kanade optical-flow tracking. It tracks up to 150 feature points between image pairs using a three-level pyramid and three parallel processing lanes.

| Item | Specification |
| --- | --- |
| Platform | AMD Kria KV260 |
| FPGA device | XCK26-SFVC784-2LV-C |
| Clock frequency | 250 MHz |
| Architecture | Three folded cores with coefficient-state reuse |
| Pyramid | Three Gaussian levels (64 × 64, 32 × 32, 16 × 16) |
| LK iterations | Up to 7 per level |
| Resource usage | 56,573 LUTs, 69,156 FFs, 247 DSPs, 477 KB BRAM |
| HLS source | [lk_coeff_triple.cpp](hardware/src/lk_coeff_triple.cpp) |
| Tracking throughput | **912.51 FPS** on EuRoC MH_05 |

Performance is measured over 1,000 adjacent frame pairs, with up to 150 features per pair. Timing includes patch extraction, packing, input/output synchronization, hardware execution, and result recovery, starting from decoded images and prepared feature coordinates.

This repository provides the accelerator xclbin and matching firmware in `hardware/`, C++ host code in `host/`, and the firmware installation script in `scripts/`.

The final three-core design uses 56,573 LUTs, 69,156 FFs, 247 DSPs, and 477 KB of BRAM, achieves 912.51 fps, and keeps an AEE of 0.3911 px on Middlebury and 0.0991 px on EuRoC.
