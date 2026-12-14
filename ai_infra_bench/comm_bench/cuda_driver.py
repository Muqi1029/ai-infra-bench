"""Stdlib-only ctypes wrapper over the NVIDIA CUDA Driver API (libcuda)."""

from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass

# CUresult codes used for explicit peer-access state handling.
CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_PEER_ACCESS_UNSUPPORTED = 217
CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
CUDA_ERROR_PEER_ACCESS_NOT_ENABLED = 705
CUDA_ERROR_NOT_SUPPORTED = 801

# CUdevice_P2PAttribute values from cuda.h.
CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK = 1
CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED = 2
CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED = 3


class CommBenchError(RuntimeError):
    """Raised when GPU inspection or communication benchmarking cannot proceed."""


@dataclass(frozen=True)
class CudaDeviceInfo:
    cuda_index: int
    name: str
    pci_bus_id: str
    total_memory_bytes: int


def normalize_pci_bus_id(bus_id: str) -> str:
    """Normalize PCI bus IDs across nvidia-smi (00000000:4F:00.0) and CUDA (0000:4f:00.0)."""
    cleaned = bus_id.strip().lower()
    parts = cleaned.split(":")
    if len(parts) == 3:
        domain = parts[0].lstrip("0") or "0"
        domain = domain.zfill(4)
        return f"{domain}:{parts[1]}:{parts[2]}"
    return cleaned


class CudaDriver:
    """Thin ctypes binding to libcuda.so.1 / nvcuda.dll with zero external deps."""

    def __init__(self, lib=None):
        if lib is not None:
            self.lib = lib
        else:
            name = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
            loader = ct.WinDLL if os.name == "nt" else ct.CDLL
            try:
                self.lib = loader(name)
            except OSError as exc:
                raise CommBenchError(
                    f"Cannot load {name}. Install the NVIDIA driver and expose GPU "
                    "devices to this environment; PyTorch and CUDA Toolkit are not required."
                ) from exc

        required_signatures = {
            "cuInit": [ct.c_uint],
            "cuDriverGetVersion": [ct.POINTER(ct.c_int)],
            "cuDeviceGetCount": [ct.POINTER(ct.c_int)],
            "cuDeviceGet": [ct.POINTER(ct.c_int), ct.c_int],
            "cuDeviceGetName": [ct.POINTER(ct.c_char), ct.c_int, ct.c_int],
            "cuDeviceGetPCIBusId": [ct.POINTER(ct.c_char), ct.c_int, ct.c_int],
            "cuDeviceTotalMem_v2": [ct.POINTER(ct.c_size_t), ct.c_int],
            "cuDeviceCanAccessPeer": [ct.POINTER(ct.c_int), ct.c_int, ct.c_int],
            "cuDevicePrimaryCtxRetain": [ct.POINTER(ct.c_void_p), ct.c_int],
            "cuCtxSetCurrent": [ct.c_void_p],
            "cuCtxSynchronize": [],
            "cuCtxEnablePeerAccess": [ct.c_void_p, ct.c_uint],
            "cuCtxDisablePeerAccess": [ct.c_void_p],
            "cuMemGetInfo_v2": [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)],
            "cuMemAlloc_v2": [ct.POINTER(ct.c_size_t), ct.c_size_t],
            "cuMemFree_v2": [ct.c_size_t],
            "cuMemsetD8_v2": [ct.c_size_t, ct.c_ubyte, ct.c_size_t],
            "cuMemAllocHost_v2": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cuMemFreeHost": [ct.c_void_p],
            "cuMemcpyPeerAsync": [
                ct.c_size_t,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
            ],
            "cuMemcpyHtoDAsync_v2": [
                ct.c_size_t,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_void_p,
            ],
            "cuMemcpyDtoHAsync_v2": [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_size_t,
                ct.c_void_p,
            ],
            "cuStreamCreate": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cuStreamDestroy_v2": [ct.c_void_p],
            "cuStreamSynchronize": [ct.c_void_p],
            "cuStreamWaitEvent": [ct.c_void_p, ct.c_void_p, ct.c_uint],
            "cuEventCreate": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cuEventDestroy_v2": [ct.c_void_p],
            "cuEventRecord": [ct.c_void_p, ct.c_void_p],
            "cuEventSynchronize": [ct.c_void_p],
            "cuEventElapsedTime": [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_void_p],
            "cuGetErrorString": [ct.c_int, ct.POINTER(ct.c_char_p)],
        }
        for symbol, argtypes in required_signatures.items():
            try:
                fn = getattr(self.lib, symbol)
            except AttributeError as exc:
                raise CommBenchError(
                    f"NVIDIA driver is missing {symbol}; update the driver."
                ) from exc
            fn.argtypes = argtypes
            fn.restype = ct.c_int

        # Optional symbols that vary slightly across driver versions.
        self._has_p2p_attr = False
        if hasattr(self.lib, "cuDeviceGetP2PAttribute"):
            fn = self.lib.cuDeviceGetP2PAttribute
            fn.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_int]
            fn.restype = ct.c_int
            self._has_p2p_attr = True

        self._release_ctx_sym = None
        for candidate in ("cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"):
            if hasattr(self.lib, candidate):
                fn = getattr(self.lib, candidate)
                fn.argtypes = [ct.c_int]
                fn.restype = ct.c_int
                self._release_ctx_sym = fn
                break

        self.check(self.lib.cuInit(0), "cuInit")

    def error_string(self, status: int) -> str:
        desc = ct.c_char_p()
        self.lib.cuGetErrorString(status, ct.byref(desc))
        return (
            desc.value.decode(errors="replace")
            if desc.value
            else f"CUDA error {status}"
        )

    def check(self, status: int, operation: str) -> None:
        if status == CUDA_SUCCESS:
            return
        raise CommBenchError(
            f"{operation}: {self.error_string(status)} (CUDA error {status})"
        )

    def driver_version(self) -> str:
        ver = ct.c_int()
        self.check(self.lib.cuDriverGetVersion(ct.byref(ver)), "cuDriverGetVersion")
        return f"{ver.value // 1000}.{ver.value % 1000 // 10}"

    def device_count(self) -> int:
        count = ct.c_int()
        self.check(self.lib.cuDeviceGetCount(ct.byref(count)), "cuDeviceGetCount")
        return count.value

    def device_handle(self, index: int) -> int:
        dev = ct.c_int()
        self.check(self.lib.cuDeviceGet(ct.byref(dev), index), f"cuDeviceGet({index})")
        return dev.value

    def device_info(self, index: int) -> CudaDeviceInfo:
        dev = self.device_handle(index)
        name_buf = ct.create_string_buffer(256)
        self.check(
            self.lib.cuDeviceGetName(name_buf, len(name_buf), dev), "cuDeviceGetName"
        )
        pci_buf = ct.create_string_buffer(256)
        self.check(
            self.lib.cuDeviceGetPCIBusId(pci_buf, len(pci_buf), dev),
            "cuDeviceGetPCIBusId",
        )
        total = ct.c_size_t()
        self.check(
            self.lib.cuDeviceTotalMem_v2(ct.byref(total), dev), "cuDeviceTotalMem_v2"
        )
        return CudaDeviceInfo(
            cuda_index=index,
            name=name_buf.value.decode(errors="replace"),
            pci_bus_id=normalize_pci_bus_id(pci_buf.value.decode(errors="replace")),
            total_memory_bytes=total.value,
        )

    def can_access_peer(self, dev_index: int, peer_index: int) -> bool:
        if dev_index == peer_index:
            return True
        dev = self.device_handle(dev_index)
        peer = self.device_handle(peer_index)
        can = ct.c_int()
        self.check(
            self.lib.cuDeviceCanAccessPeer(ct.byref(can), dev, peer),
            f"cuDeviceCanAccessPeer({dev_index}, {peer_index})",
        )
        return bool(can.value)

    def p2p_attribute(self, attr: int, src_index: int, dst_index: int) -> int | None:
        if not self._has_p2p_attr or src_index == dst_index:
            return None
        val = ct.c_int()
        status = self.lib.cuDeviceGetP2PAttribute(
            ct.byref(val),
            attr,
            self.device_handle(src_index),
            self.device_handle(dst_index),
        )
        if status in (CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_SUPPORTED):
            return None
        self.check(status, f"cuDeviceGetP2PAttribute({attr}, {src_index}, {dst_index})")
        return val.value

    def retain_primary_ctx(self, index: int) -> ct.c_void_p:
        ctx = ct.c_void_p()
        self.check(
            self.lib.cuDevicePrimaryCtxRetain(ct.byref(ctx), self.device_handle(index)),
            f"cuDevicePrimaryCtxRetain({index})",
        )
        return ctx

    def release_primary_ctx(self, index: int) -> None:
        if self._release_ctx_sym is not None:
            self._release_ctx_sym(self.device_handle(index))

    def set_ctx(self, ctx: ct.c_void_p) -> None:
        self.check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def ctx_synchronize(self) -> None:
        self.check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def enable_peer_access(self, peer_ctx: ct.c_void_p) -> bool:
        """Enable direct peer access from current context to peer_ctx.

        Returns True when direct P2P is active, False if unsupported by hardware/BIOS.
        """
        status = self.lib.cuCtxEnablePeerAccess(peer_ctx, 0)
        if status in (CUDA_SUCCESS, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED):
            return True
        if status == CUDA_ERROR_PEER_ACCESS_UNSUPPORTED:
            return False
        self.check(status, "cuCtxEnablePeerAccess")
        return False

    def disable_peer_access(self, peer_ctx: ct.c_void_p) -> None:
        status = self.lib.cuCtxDisablePeerAccess(peer_ctx)
        if status in (
            CUDA_SUCCESS,
            CUDA_ERROR_PEER_ACCESS_NOT_ENABLED,
            CUDA_ERROR_PEER_ACCESS_UNSUPPORTED,
        ):
            return
        self.check(status, "cuCtxDisablePeerAccess")

    def mem_info(self) -> tuple[int, int]:
        free_b = ct.c_size_t()
        total_b = ct.c_size_t()
        self.check(
            self.lib.cuMemGetInfo_v2(ct.byref(free_b), ct.byref(total_b)),
            "cuMemGetInfo_v2",
        )
        return free_b.value, total_b.value

    def alloc_device(self, nbytes: int, fill_byte: int | None = 0x3C) -> ct.c_size_t:
        ptr = ct.c_size_t()
        self.check(
            self.lib.cuMemAlloc_v2(ct.byref(ptr), nbytes), f"cuMemAlloc_v2({nbytes})"
        )
        if fill_byte is not None and nbytes > 0:
            self.check(
                self.lib.cuMemsetD8_v2(ptr, fill_byte & 0xFF, nbytes), "cuMemsetD8_v2"
            )
        return ptr

    def free_device(self, ptr: ct.c_size_t | None) -> None:
        if ptr is not None and ptr.value:
            self.lib.cuMemFree_v2(ptr)

    def alloc_pinned_host(self, nbytes: int) -> ct.c_void_p:
        ptr = ct.c_void_p()
        self.check(
            self.lib.cuMemAllocHost_v2(ct.byref(ptr), nbytes),
            f"cuMemAllocHost_v2({nbytes})",
        )
        if nbytes > 0:
            ct.memset(ptr, 0x3C, nbytes)
        return ptr

    def free_pinned_host(self, ptr: ct.c_void_p | None) -> None:
        if ptr is not None and ptr.value:
            self.lib.cuMemFreeHost(ptr)

    def create_stream(self, flags: int = 0) -> ct.c_void_p:
        stream = ct.c_void_p()
        self.check(self.lib.cuStreamCreate(ct.byref(stream), flags), "cuStreamCreate")
        return stream

    def destroy_stream(self, stream: ct.c_void_p | None) -> None:
        if stream is not None and stream.value:
            self.lib.cuStreamDestroy_v2(stream)

    def stream_synchronize(self, stream: ct.c_void_p) -> None:
        self.check(self.lib.cuStreamSynchronize(stream), "cuStreamSynchronize")

    def stream_wait_event(self, stream: ct.c_void_p, event: ct.c_void_p) -> None:
        self.check(self.lib.cuStreamWaitEvent(stream, event, 0), "cuStreamWaitEvent")

    def create_event(self, flags: int = 0) -> ct.c_void_p:
        event = ct.c_void_p()
        self.check(self.lib.cuEventCreate(ct.byref(event), flags), "cuEventCreate")
        return event

    def destroy_event(self, event: ct.c_void_p | None) -> None:
        if event is not None and event.value:
            self.lib.cuEventDestroy_v2(event)

    def record_event(self, event: ct.c_void_p, stream: ct.c_void_p) -> None:
        self.check(self.lib.cuEventRecord(event, stream), "cuEventRecord")

    def synchronize_event(self, event: ct.c_void_p) -> None:
        self.check(self.lib.cuEventSynchronize(event), "cuEventSynchronize")

    def elapsed_ms(self, start: ct.c_void_p, end: ct.c_void_p) -> float:
        ms = ct.c_float()
        self.check(
            self.lib.cuEventElapsedTime(ct.byref(ms), start, end), "cuEventElapsedTime"
        )
        return float(ms.value)

    def memcpy_peer_async(
        self,
        dst_ptr: ct.c_size_t,
        dst_ctx: ct.c_void_p,
        src_ptr: ct.c_size_t,
        src_ctx: ct.c_void_p,
        nbytes: int,
        stream: ct.c_void_p,
    ) -> None:
        self.check(
            self.lib.cuMemcpyPeerAsync(
                dst_ptr, dst_ctx, src_ptr, src_ctx, nbytes, stream
            ),
            "cuMemcpyPeerAsync",
        )

    def memcpy_htod_async(
        self,
        dst_ptr: ct.c_size_t,
        src_host: ct.c_void_p,
        nbytes: int,
        stream: ct.c_void_p,
    ) -> None:
        self.check(
            self.lib.cuMemcpyHtoDAsync_v2(dst_ptr, src_host, nbytes, stream),
            "cuMemcpyHtoDAsync_v2",
        )

    def memcpy_dtoh_async(
        self,
        dst_host: ct.c_void_p,
        src_ptr: ct.c_size_t,
        nbytes: int,
        stream: ct.c_void_p,
    ) -> None:
        self.check(
            self.lib.cuMemcpyDtoHAsync_v2(dst_host, src_ptr, nbytes, stream),
            "cuMemcpyDtoHAsync_v2",
        )
