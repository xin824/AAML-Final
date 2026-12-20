#!/usr/bin/env python3
"""RV32IM instruction-count emulator for the firmware ELF (member C).

Runs build/sw/main.elf in Unicorn, answers the UART menu, and makes mcycle
return the number of executed instructions, so the firmware's own "Cycles:"
line (and the per-op table of a TFLM_OP_PROFILE build) report instruction
counts.  NPU START/STATUS (CUSTOM-0, funct3=3) are executed by a numpy model
of DESIGN.md v1 and cost 0 instructions, so the numbers are the CPU-side work.

This is a proxy for board cycles (no cache misses, multiply/load latency or
NPU time), good for comparing software changes before using the board.

usage: PYTHONPATH=~/.pylib-uc python3 rv_sim.py <main.elf> [-n samples] [-k keys]
"""
import argparse
import os, struct
import sys
import time

import numpy as np
from unicorn import (UC_ARCH_RISCV, UC_HOOK_BLOCK, UC_HOOK_INTR,
                     UC_MODE_RISCV32, Uc, UcError)
from unicorn.riscv_const import UC_RISCV_REG_PC, UC_RISCV_REG_X0

DDR_BASE, DDR_SIZE = 0x60000000, 256 << 20
UART_BASE = 0x40005000
CSR_PATCH_OPCODE = 0x7B  # custom-3: patched "csrr rd, mcycle[h]"

ap = argparse.ArgumentParser()
ap.add_argument('elf')
ap.add_argument('-n', type=int, default=1, help='stop after N test cases')
ap.add_argument('-k', default='t', help='keys typed into the menu')
ap.add_argument('-q', action='store_true', help='only print summary lines')
ap.add_argument('--blocks', metavar='FILE',
                help='write per-basic-block counts (addr ninsn hits) to FILE')
args = ap.parse_args()

mu = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
mu.mem_map(DDR_BASE, DDR_SIZE)

# ---- load ELF32 PT_LOAD segments --------------------------------------------
elf = open(args.elf, 'rb').read()
assert elf[:4] == b'\x7fELF' and elf[4] == 1, 'need an ELF32 file'
e_entry, e_phoff = struct.unpack_from('<II', elf, 24)[0], struct.unpack_from('<I', elf, 28)[0]
e_phentsize, e_phnum = struct.unpack_from('<HH', elf, 42)
text_ranges = []
for i in range(e_phnum):
    p_type, p_off, p_vaddr, _, p_filesz, p_memsz, p_flags, _ = struct.unpack_from(
        '<8I', elf, e_phoff + i * e_phentsize)
    if p_type != 1 or p_filesz == 0:
        continue
    mu.mem_write(p_vaddr, elf[p_off:p_off + p_filesz])
    if p_flags & 1:  # executable
        text_ranges.append((p_vaddr, p_filesz))

# ---- patch csrr mcycle / mcycleh / cycle / cycleh into a trapping opcode ----
CSR_LO, CSR_HI = (0xB00, 0xC00), (0xB80, 0xC80)
patched = 0
for base, size in text_ranges:
    words = np.frombuffer(bytes(mu.mem_read(base, size - size % 4)), dtype='<u4').copy()
    csr = words >> 20
    is_csrr = ((words & 0x7F) == 0x73) & (((words >> 12) & 7) == 2) & (((words >> 15) & 31) == 0)
    lo = is_csrr & np.isin(csr, CSR_LO)
    hi = is_csrr & np.isin(csr, CSR_HI)
    rd = words & (31 << 7)
    words[lo] = CSR_PATCH_OPCODE | rd[lo] | (0 << 12)
    words[hi] = CSR_PATCH_OPCODE | rd[hi] | (1 << 12)
    patched += int(lo.sum() + hi.sum())
    mu.mem_write(base, words.tobytes())

# ---- instruction counter ----------------------------------------------------
icount = 0


def on_block(uc, addr, size, _):
    global icount
    icount += size >> 2


block_hits = {}


def on_block_prof(uc, addr, size, _):
    global icount
    icount += size >> 2
    k = (addr, size)
    block_hits[k] = block_hits.get(k, 0) + 1


mu.hook_add(UC_HOOK_BLOCK, on_block_prof if args.blocks else on_block)

# ---- UART -------------------------------------------------------------------
keys = list(args.k)
out = []
line = []
cases_seen = 0
in_table = False
idle_polls = 0
t0 = time.time()


def emit(ch):
    global cases_seen
    if ch == '\r':
        return
    if ch != '\n':
        line.append(ch)
        return
    s = ''.join(line)
    line.clear()
    out.append(s)
    if s.startswith('========== Running Test Case'):
        cases_seen += 1
        if cases_seen > args.n:
            mu.emu_stop()
            return
    global in_table
    if s.startswith('Per-op'):
        in_table = True
    if not args.q or in_table or any(k in s for k in ('Cycles', 'PASS', 'FAIL')):
        print(s, flush=True)
    if s.startswith('TOTAL'):
        in_table = False


def uart_read(uc, offset, size, _):
    if offset == 0x0:  # RX
        return ord(keys.pop(0)) if keys else 0
    global idle_polls
    if offset == 0x8:  # status: RX ready if keys pending; TX never full
        if not keys:
            idle_polls += 1
            if idle_polls > 100000:  # waiting for input that never comes
                uc.emu_stop()
        return 1 if keys else 0
    return 0


def uart_write(uc, offset, size, value, _):
    global idle_polls
    idle_polls = 0
    if offset == 0x4:
        emit(chr(value & 0xFF))


mu.mmio_map(UART_BASE, 0x1000, uart_read, None, uart_write, None)

# ---- NPU model (DESIGN.md v1) + patched CSR reads ---------------------------
npu_state, npu_err, npu_jobs = 0, 0, 0


def srdhm(a, b):
    ab = a * b
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    x = ab + nudge
    return np.where(x >= 0, x >> 31, -((-x) >> 31))  # C division truncates


def rdbpot(x, e):
    mask = (1 << e) - 1
    rem = x & mask
    thr = (mask >> 1) + (x < 0)
    return (x >> e) + (rem > thr)


def wrap32(x):
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def read_rows(base, rows, row_stride, length):
    if rows * length == 0:
        return np.zeros((rows, length), np.int64)
    span = (rows - 1) * row_stride + length
    buf = np.frombuffer(bytes(mu.mem_read(base, span)), dtype=np.int8)
    return np.lib.stride_tricks.as_strided(buf, (rows, length), (row_stride, 1)).astype(np.int64)


def npu_gemm(desc_addr, xrows=None):
    """FC/BMM job; xrows: X as M rows of K bytes instead of DDR (X reuse)."""
    v = struct.unpack('<24I', bytes(mu.mem_read(desc_addr, 96)))
    s = lambda x: x - (1 << 32) if x & 0x80000000 else x
    if v[0] != 1 or v[1] & ~0x43 or any(v[21:24]):
        return 1
    flags = v[1]
    X, W, Y, Q = v[2:6]
    M, N, K, B = v[6:10]
    xrs, wrs, yrs, xbs, wbs, ybs = (s(x) for x in v[10:16])
    xo, wo, yzp, cmin, cmax = (s(x) for x in v[16:21])
    nq = N if flags & 2 else 1
    q = np.frombuffer(bytes(mu.mem_read(Q, 12 * nq)), dtype='<i4').reshape(nq, 3).astype(np.int64)
    bias, mult, shift = q[:, 0], q[:, 1], q[:, 2]
    for b in range(B):
        x = (read_rows(X + b * xbs, M, xrs, K) if xrows is None else xrows) + xo
        if flags & 1:
            w = read_rows(W + b * wbs, K, wrs, N).T + wo  # [K][N] -> [N][K]
        else:
            w = read_rows(W + b * wbs, N, wrs, K) + wo
        acc = wrap32(wrap32(x @ w.T) + bias)
        left = np.maximum(shift, 0)
        right = np.maximum(-shift, 0)
        r = rdbpot(srdhm(wrap32(acc << left), mult), right) + yzp
        r = np.clip(r, cmin, cmax).astype(np.int8)
        for m in range(M):
            mu.mem_write(Y + b * ybs + m * yrs, r[m].tobytes())
    return 0


# X reuse (flags bit 6, DESIGN.md): the hardware's tag and the rows its W slot
# 0 holds after the last job, as npu_dispatch.v keeps them.
xtag = None
x_reused = x_stale = 0


def npu_job(desc_addr):
    global xtag, x_reused, x_stale
    v = struct.unpack('<24I', bytes(mu.mem_read(desc_addr, 96)))
    tag, xtag = xtag, None  # the tag lives from one DONE to the next START
    flags, X, Y = v[1], v[2], v[4]
    M, N, K = v[6], v[7], v[8]
    xrs, yrs = v[10], v[12]
    if flags & 16:
        return npu_softmax(desc_addr)
    if flags & 4:
        err = npu_layernorm(desc_addr)
        if not err:  # its Y rows also went to W slot 0
            xtag = (Y, yrs, M, N, read_rows(Y, M, yrs, N))
        return err
    xs = flags & 2 and not flags & 1 and v[9] == 1 and 32 <= M <= 125 and 1 <= K <= 512
    reuse = xs and flags & 64 and tag is not None and tag[:4] == (X, xrs, M, K)
    if reuse:
        x_reused += 1
        if not np.array_equal(tag[4], read_rows(X, M, xrs, K)):
            x_stale += 1
            print('\n[rv_sim] X reuse at X=0x%08x, but the CPU changed X since' % X)
    err = npu_gemm(desc_addr, tag[4] if reuse else None)
    apart = Y + (M - 1) * yrs + N - 1 < X or Y > X + (M - 1) * xrs + K - 1
    if not err and xs and apart:
        xtag = tag if reuse else (X, xrs, M, K, read_rows(X, M, xrs, K))
    return err


def npu_layernorm(desc_addr):
    """LAYERNORM job (flags bit 2): npu_sw_layernorm in npu_sw_model.cc."""
    v = struct.unpack('<24I', bytes(mu.mem_read(desc_addr, 96)))
    s = lambda x: x - (1 << 32) if x & 0x80000000 else x
    flags, X, O, Y, S = v[1], v[2], v[3], v[4], v[5]
    M, N = v[6], v[7]
    xrs, ors, yrs = s(v[10]), s(v[11]), s(v[12])
    fused, gather, gmax = flags & 8, flags & 32, v[14]
    if (v[0] != 1 or flags & ~(4 | 8 | 32) or (gather and (not fused or gmax >> 28)) or
            (not gather and gmax) or not (1 <= M <= 125 and 1 <= N <= 512) or v[8] or
            v[9] or xrs < N or yrs < N or (ors and ors < N) or v[13] >> 16 or v[15] or
            v[16] or any(v[20:24])):
        return 1
    if any(not t or t & 3 for t in (v[17], v[18], v[19], S)):
        return 1
    small = bytes(mu.mem_read(S, 14336 if gather else 13312))
    i32 = lambda at, n=256: np.frombuffer(small, '<i4', n, at).astype(np.int64)
    rsqtab = np.frombuffer(small, np.int8, 256, 2048).astype(np.int64)
    rsqok = np.frombuffer(small, np.uint8, 256, 2304)
    idx = np.frombuffer(small, np.uint8, N, 2560).astype(np.int64)
    zx = (v[13] & 0xff) - ((v[13] & 0x80) << 1)
    z7 = ((v[13] >> 8) & 0xff) - ((v[13] & 0x8000) >> 7)

    def sext(a, w):
        a = np.asarray(a, np.int64) & ((1 << w) - 1)
        return a - (((a >> (w - 1)) & 1) << w)

    def quant(thr, val, w):  # npu_ln_quant
        x, t, i = sext(val, w), sext(thr, w), np.zeros(np.shape(val), np.int64)
        for step in (128, 64, 32, 16, 8, 4, 2, 1):
            i += step * (t[i + step] <= x)
        return i - 128

    def q30(at, a, b):  # QT(t1[a] + t2[b]), tables t1, t2, thr at `at`
        return quant(i32(at + 2048), i32(at)[a] + i32(at + 1024)[b], 30)

    def thr_index(thr, total):  # largest i with sat18(thr[i]) <= total
        t, i = np.clip(thr, -131072, 131071), 0
        for step in (128, 64, 32, 16, 8, 4, 2, 1):
            if t[i + step] <= total:
                i += step
        return i

    def table(addr, rows, cols):
        buf = np.frombuffer(bytes(mu.mem_read(addr, rows * cols)), dtype=np.int8)
        return buf.reshape(rows, cols).astype(np.int64)

    sqall, t127, t129 = table(v[17], 256, 256), table(v[18], 256, N), table(v[19], 256, 256)
    thr1, thr2, mt = i32(0), i32(1024), i32(6144)
    goff = np.frombuffer(small, '<u4', M, 13312) if gather else None
    for r in range(M):
        if gather and goff[r] > gmax:
            return 6
        xr = read_rows(X + int(goff[r]), 1, 0, N)[0] if gather else read_rows(X + r * xrs, 1, 0, N)[0]
        if fused:
            xr = q30(10240, xr + 128, read_rows(O + r * ors, 1, 0, N)[0] + 128)
        mean = thr_index(thr1, int(xr.sum()))
        var = thr_index(thr2, int(sqall[mean, xr + 128].sum()))
        if not rsqok[var]:
            return 5
        t7 = t127[rsqtab[var] + 128]
        t9 = t129[mean, t7 + 128]
        t130 = q30(3072, idx, t9 + 128)
        t128 = quant(mt, (xr - zx) * (t7 - z7), 18)
        y = q30(7168, t128 + 128, t130 + 128).astype(np.int8)
        mu.mem_write(Y + r * yrs, y.tobytes())
    return 0


def npu_softmax(desc_addr):
    """SOFTMAX job (flags bit 4), see DESIGN.md."""
    v = struct.unpack('<24I', bytes(mu.mem_read(desc_addr, 96)))
    X, Y, T, M, N, xrs, yrs = v[2], v[4], v[5], v[6], v[7], v[10], v[12]
    if v[0] != 1 or v[1] != 16 or v[3] or v[8] or v[9] or v[11] or any(v[13:24]) or not (
            1 <= M <= 65535 and 1 <= N <= 256):
        return 1
    tables = bytes(mu.mem_read(T, 2304))
    exp0, exp_acc = (np.frombuffer(tables, '<i4', 256, at).astype(np.int64) for at in (0, 1024))
    lut = np.frombuffer(tables, np.int8, 256, 2048).astype(np.int64)
    satshl = lambda x, e: np.clip(x << e, -(1 << 31), (1 << 31) - 1)
    y = lut[read_rows(X, M, xrs, N) + 128]
    k = y.max(1, keepdims=True) - y
    total = exp_acc[k].sum(1)
    lz = np.array([32 - int(t).bit_length() for t in total])
    d = (total << lz) >> 1                 # normalised to [0.5, 1) in Q0.31
    q = 1515870810 + srdhm(d, -1010580540)
    for _ in range(3):
        q = q + satshl(srdhm(q, (1 << 29) - srdhm(d, q)), 2)
    h = srdhm(exp0[k], satshl(q, 1)[:, None])
    e = (35 - lz)[:, None]
    rem, half = h & ((1 << e) - 1), ((1 << e) - 1) >> 1
    out = np.clip((h >> e) + (rem > half) - 128, -128, 127).astype(np.int8)
    for m in range(M):
        mu.mem_write(Y + m * yrs, out[m].tobytes())
    return 0


def on_intr(uc, intno, _):
    global npu_state, npu_err, npu_jobs
    # Unicorn sometimes reports the PC after the trapping instruction.
    pc = uc.reg_read(UC_RISCV_REG_PC)
    for cand in (pc - 4, pc):
        insn = struct.unpack('<I', bytes(uc.mem_read(cand, 4)))[0]
        if (insn & 0x7F) in (CSR_PATCH_OPCODE, 0x0B):
            pc = cand
            break
    opc, rd = insn & 0x7F, (insn >> 7) & 31
    f3, rs1, rs2, f7 = (insn >> 12) & 7, (insn >> 15) & 31, (insn >> 20) & 31, insn >> 25
    reg = lambda r: uc.reg_read(UC_RISCV_REG_X0 + r) if r else 0
    if opc == CSR_PATCH_OPCODE:
        val = (icount >> 32) if f3 else (icount & 0xFFFFFFFF)
    elif opc == 0x0B and f3 == 3:
        if f7 == 0:  # START
            if npu_state == 1:
                val = 1
            elif reg(rs2) != 96 or reg(rs1) & 3:
                val = 2
            else:
                if os.environ.get('NPU_LOG') and npu_jobs < int(os.environ['NPU_LOG']):
                    w = struct.unpack('<24I', bytes(uc.mem_read(reg(rs1), 96)))
                    print('[npu] pc=0x%08x desc=0x%08x %s' % (pc, reg(rs1), ' '.join('%x' % x for x in w[:13])))
                npu_err = npu_job(reg(rs1))
                npu_state = 3 if npu_err else 2
                npu_jobs += 1
                val = 0
        elif f7 == 1:  # STATUS
            val = npu_state | (npu_err << 8 if npu_state == 3 else 0)
        else:
            val = 0
    else:
        print('\n[rv_sim] unhandled trap %d at pc=0x%08x insn=0x%08x' % (intno, pc, insn))
        uc.emu_stop()
        return
    if rd:
        uc.reg_write(UC_RISCV_REG_X0 + rd, val & 0xFFFFFFFF)
    uc.reg_write(UC_RISCV_REG_PC, pc + 4)


mu.hook_add(UC_HOOK_INTR, on_intr)

print('[rv_sim] %s: patched %d mcycle reads, entry 0x%08x' % (args.elf, patched, e_entry))
try:
    mu.emu_start(e_entry, 0)
except UcError as e:
    print('\n[rv_sim] stopped: %s at pc=0x%08x' % (e, mu.reg_read(UC_RISCV_REG_PC)))
if line:
    print(''.join(line))
if args.blocks:
    with open(args.blocks, 'w') as bf:
        for (a, sz), c in sorted(block_hits.items()):
            bf.write('%08x %d %d\n' % (a, sz >> 2, c))
print('[rv_sim] %.0f M instructions total, %d NPU jobs, %.0f s host time'
      % (icount / 1e6, npu_jobs, time.time() - t0))
print('[rv_sim] X reuse: %d jobs took X from the W buffer, %d stale' % (x_reused, x_stale))
