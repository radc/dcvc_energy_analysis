#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, time, json, threading, csv, subprocess, shlex, os
from datetime import datetime

# ---- NVML (nvidia-ml-py ou nvidia-ml-py3) ----
try:
    from pynvml import (
        nvmlInit, nvmlShutdown, nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetPowerUsage
    )
except Exception:
    import importlib
    _nv = importlib.import_module("nvidia_ml_py3")
    nvmlInit = _nv.nvmlInit
    nvmlShutdown = _nv.nvmlShutdown
    nvmlDeviceGetHandleByIndex = _nv.nvmlDeviceGetHandleByIndex
    nvmlDeviceGetPowerUsage = _nv.nvmlDeviceGetPowerUsage


class GPUPowerSampler:
    """Amostrador de potência (W) por NVML, com start/stop e linha do tempo contínua."""
    def __init__(self, gpu_index=0, interval=0.05):
        self.gpu_index = gpu_index
        self.interval = interval
        self.samples = []              # [(t_rel_s, W), ...]
        self._thread = None
        self._stop = threading.Event()
        self._handle = None
        self._running = False
        self._t0 = None
        self._t_offset = 0.0           # costura janelas

    def _run(self):
        t_prev = time.time()
        while not self._stop.is_set():
            w = nvmlDeviceGetPowerUsage(self._handle) / 1000.0
            now = time.time()
            self._current.append((now - self._t0, w))
            sleep_left = self.interval - (now - t_prev)
            t_prev = now
            if sleep_left > 0:
                time.sleep(sleep_left)

    def start(self):
        if self._running:
            return
        if self._handle is None:
            nvmlInit()
            self._handle = nvmlDeviceGetHandleByIndex(self.gpu_index)
        self._stop.clear()
        self._current = []
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._running = True

    def stop(self):
        if not self._running:
            return
        # amostra final
        w = nvmlDeviceGetPowerUsage(self._handle) / 1000.0
        now = time.time()
        self._current.append((now - self._t0, w))
        # encerra thread
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._running = False
        # costura na timeline global
        if self._current:
            base = self._t_offset - self._current[0][0]  # ~-0
            for t, pw in self._current:
                self.samples.append((t + base, pw))
            self._t_offset = self.samples[-1][0]
        self._current = None

    def shutdown(self):
        if self._running:
            self.stop()
        if self._handle is not None:
            nvmlShutdown()
            self._handle = None

    def energy_joules(self, baseline_w=0.0):
        """Integra potência (P-baseline) pela regra do trapézio."""
        if len(self.samples) < 2:
            return 0.0
        e = 0.0
        for (t0, p0), (t1, p1) in zip(self.samples[:-1], self.samples[1:]):
            dt = t1 - t0
            p0c = max(0.0, p0 - baseline_w)
            p1c = max(0.0, p1 - baseline_w)
            e += (p0c + p1c) * 0.5 * dt
        return e


def measure_baseline_trace(gpu_index=0, seconds=10.0, interval=0.05):
    """
    Mede baseline por 'seconds' em idle (antes de qualquer CUDA do alvo).
    Retorna (baseline_media_W, samples=[(t_s, W), ...]).
    """
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(gpu_index)
    samples = []
    t0 = time.time()
    t_prev = t0
    while True:
        now = time.time()
        w = nvmlDeviceGetPowerUsage(handle) / 1000.0
        samples.append((now - t0, w))
        if now - t0 >= seconds:
            break
        sleep_left = interval - (now - t_prev)
        t_prev = now
        if sleep_left > 0:
            time.sleep(sleep_left)
    nvmlShutdown()
    avg = sum(p for _, p in samples) / len(samples) if samples else 0.0
    return avg, samples


def main():
    parser = argparse.ArgumentParser(
        description="Wrapper para medir energia/potência da GPU ao executar test_video.py (com baseline idle)."
    )
    # Alvo de medição
    parser.add_argument("--gpu", type=int, default=0, help="Índice da GPU para NVML (ex.: 1)")
    parser.add_argument("--interval", type=float, default=0.05, help="Intervalo de amostragem (s)")
    parser.add_argument("--baseline_seconds", type=float, default=10.0, help="Tempo de baseline idle (s)")
    # Saídas
    parser.add_argument("--power_csv", default=None, help="CSV (time_s,power_W) do período medido")
    parser.add_argument("--baseline_csv", default=None, help="CSV (time_s,power_W) do baseline idle")
    parser.add_argument("--summary_json", default=None, help="JSON resumo")
    parser.add_argument("--stdout_log", default=None, help="Arquivo para stdout do subprocesso (opcional)")
    parser.add_argument("--stderr_log", default=None, help="Arquivo para stderr do subprocesso (opcional)")
    # Comando (padrão: seu test_video.py com os argumentos dados)
    parser.add_argument(
        "--cmd",
        required=True,        
        help="Comando a executar (string única)."
    )
    args = parser.parse_args()

    # --- diretório de saída padrão
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"wrap_gpu{args.gpu}_{ts}"
    power_csv = args.power_csv or os.path.join("results", f"power_{tag}.csv")
    baseline_csv = args.baseline_csv or os.path.join("results", f"baseline_{tag}.csv")
    summary_json = args.summary_json or os.path.join("results", f"summary_{tag}.json")

    # --- 1) baseline idle (antes de qualquer CUDA do alvo) + salva CSV
    baseline_w, baseline_samples = measure_baseline_trace(
        gpu_index=args.gpu,
        seconds=args.baseline_seconds,
        interval=args.interval
    )
    with open(baseline_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "power_W"]); w.writerows(baseline_samples)
    print(json.dumps({"baseline_W": baseline_w,
                      "baseline_seconds": args.baseline_seconds,
                      "baseline_csv": baseline_csv}, indent=2))

    # --- 2) configura amostrador e executa subprocesso
    sampler = GPUPowerSampler(gpu_index=args.gpu, interval=args.interval)

    # prepara logs do subprocesso
    stdout_f = open(args.stdout_log, "w") if args.stdout_log else subprocess.DEVNULL
    stderr_f = open(args.stderr_log, "w") if args.stderr_log else subprocess.DEVNULL

    # inicia medição e comando
    cmd_list = shlex.split(args.cmd)
    t0 = time.time()
    sampler.start()
    proc = subprocess.Popen(cmd_list, stdout=stdout_f, stderr=stderr_f)
    ret = proc.wait()
    sampler.stop()
    t1 = time.time()

    # fecha logs (se abertos)
    if stdout_f is not subprocess.DEVNULL:
        stdout_f.close()
    if stderr_f is not subprocess.DEVNULL:
        stderr_f.close()

    sampler.shutdown()

    # --- 3) integra energia (baseline-subtracted) e salva resultados
    energy_J = sampler.energy_joules(baseline_w=baseline_w)
    energy_Wh = energy_J / 3600.0
    wall_s = t1 - t0
    avg_power = energy_J / wall_s if wall_s > 0 else 0.0

    # CSV do traço principal
    with open(power_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "power_W"]); w.writerows(sampler.samples)

    # JSON resumo
    summary = {
        "cmd": args.cmd,
        "gpu_index": args.gpu,
        "interval_s": args.interval,
        "baseline_W": baseline_w,
        "baseline_seconds": args.baseline_seconds,
        "baseline_csv": baseline_csv,
        "return_code": ret,
        "wall_time_s": wall_s,
        "energy_J": energy_J,
        "energy_Wh": energy_Wh,
        "avg_power_W": avg_power,
        "power_csv": power_csv,
        "stdout_log": args.stdout_log,
        "stderr_log": args.stderr_log,
        "samples_count": len(sampler.samples),
        "timestamp": ts,
    }
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Baseline samples saved to: {baseline_csv}")
    print(f"Power samples saved to: {power_csv}")
    print(f"Summary saved to: {summary_json}")


if __name__ == "__main__":
    main()
