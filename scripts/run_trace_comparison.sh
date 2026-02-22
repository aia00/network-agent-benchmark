#!/bin/bash
#
# Run trace replay benchmark comparing 3 strategies:
#   1. Default (baseline)
#   2. Online_Bandit (RL)
#   3. Online_LLM (LLM)
#
# Each strategy runs separately across all Errant traces and traffic patterns.
# Only Online_LLM uses time scaling (for slow LLM inference).
#
# Usage:
#   sudo ./scripts/run_trace_comparison.sh
#   sudo OLLAMA_MODEL=qwen2.5:32b ./scripts/run_trace_comparison.sh
#

set -e

cd "$(dirname "$0")/.."

# Configuration
LLM_TIME_SCALE="${LLM_TIME_SCALE:-0.1}"   # Only for LLM (10x slower)
OLLAMA_MODEL="${OLLAMA_MODEL:-llama3}"  # Default model

# Errant traces (real mobile network data)
ERRANT_ENVS="Errant_telenor_3g_good Errant_telenor_4g_good Errant_telenor_4g_bad Errant_universal_3g_bad Errant_universal_4g_good Errant_universal_4g_bad Errant_universal_geosat_universal Errant_starlink_leosat_universal"

# Traffic patterns (all 7)
ALL_PATTERNS="Bulk_Transfer High_Concurrency Short_Burst Small_Transfer Reverse_Mode Bidirectional UDP_Streaming_100M"

# Output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR="output/comparison_${TIMESTAMP}"
mkdir -p "$OUTDIR"

echo "=============================================="
echo "Errant Trace Replay Strategy Comparison"
echo "=============================================="
echo "LLM time scale: ${LLM_TIME_SCALE} (only for Online_LLM)"
echo "Ollama model:   ${OLLAMA_MODEL}"
echo "Environments:   Errant (8 mobile traces)"
echo "Patterns:       ${ALL_PATTERNS}"
echo "Output dir:     ${OUTDIR}"
echo "=============================================="
echo ""

# Cooldown between runs to ensure fair comparison
COOLDOWN="${COOLDOWN:-10}"  # seconds between strategy runs

# Run 1: Default (baseline) - real-time, no slowdown needed
echo "[1/3] Running Default (baseline)..."
echo "      Envs: Errant traces"
echo "      Patterns: all"
python3 run.py \
    --envs ${ERRANT_ENVS} \
    --patterns ${ALL_PATTERNS} \
    --time-scale 1.0 \
    --strategies Default

LATEST=$(ls -td output/run_* 2>/dev/null | head -1)
if [ -n "$LATEST" ]; then
    mv "$LATEST" "${OUTDIR}/run_default"
    echo "  -> Saved to ${OUTDIR}/run_default"
fi

# Cooldown: let CPU/memory settle, drop caches
echo "  Cooling down ${COOLDOWN}s..."
sync
echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
sleep ${COOLDOWN}
echo ""

# Run 2: Online_Bandit (RL) - real-time, Python is fast enough
echo "[2/3] Running Online_Bandit (RL)..."
echo "      Envs: Errant traces"
echo "      Patterns: all"
python3 run.py \
    --envs ${ERRANT_ENVS} \
    --patterns ${ALL_PATTERNS} \
    --time-scale 1.0 \
    --strategies Online_Bandit

LATEST=$(ls -td output/run_* 2>/dev/null | head -1)
if [ -n "$LATEST" ]; then
    mv "$LATEST" "${OUTDIR}/run_online_bandit"
    echo "  -> Saved to ${OUTDIR}/run_online_bandit"
fi

# Cooldown
echo "  Cooling down ${COOLDOWN}s..."
sync
echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
sleep ${COOLDOWN}
echo ""

# Run 3: Online_LLM - slowed down for LLM inference
echo "[3/3] Running Online_LLM (model: ${OLLAMA_MODEL}, time_scale: ${LLM_TIME_SCALE})..."
echo "      Envs: Errant traces"
echo "      Patterns: all"
OLLAMA_MODEL="${OLLAMA_MODEL}" python3 run.py \
    --envs ${ERRANT_ENVS} \
    --patterns ${ALL_PATTERNS} \
    --time-scale ${LLM_TIME_SCALE} \
    --strategies Online_LLM

LATEST=$(ls -td output/run_* 2>/dev/null | head -1)
if [ -n "$LATEST" ]; then
    mv "$LATEST" "${OUTDIR}/run_online_llm"
    echo "  -> Saved to ${OUTDIR}/run_online_llm"
fi
echo ""

echo "=============================================="
echo "Comparison complete!"
echo "Results saved to: ${OUTDIR}"
echo ""
echo "Summary:"
echo "  - 8 Errant traces (3G/4G/Satellite)"
echo "  - 7 traffic patterns (all)"
echo "  - 3 strategies (Default, Online_Bandit, Online_LLM)"
echo "  - Total: 8 x 7 x 3 = 168 test cases"
echo ""
echo "Files:"
ls -la "${OUTDIR}"/ 2>/dev/null || true

echo ""
echo "To compare throughput:"
echo "  grep throughput ${OUTDIR}/run_default/results.csv"
echo "  grep throughput ${OUTDIR}/run_online_bandit/results.csv"
echo "  grep throughput ${OUTDIR}/run_online_llm/results.csv"
