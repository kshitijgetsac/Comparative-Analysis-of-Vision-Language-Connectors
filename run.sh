#!/bin/bash
# Simple runner script that handles Python paths correctly

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Add project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:${SCRIPT_DIR}"

echo "================================================"
echo "MULTIMODAL LLM PROJECT - RUNNER SCRIPT"
echo "================================================"
echo "Working directory: $SCRIPT_DIR"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

# Parse command
COMMAND="$1"
shift

case "$COMMAND" in
    precompute)
        echo "Running: Precompute Features"
        python scripts/precompute_features.py "$@"
        ;;
    train)
        echo "Running: Train Connector"
        python scripts/train_connector.py "$@"
        ;;
    evaluate)
        echo "Running: Evaluation"
        python scripts/evaluate.py "$@"
        ;;
    lora)
        echo "Running: LoRA Training"
        python scripts/train_lora.py "$@"
        ;;
    check)
        echo "Running: Requirements Check"
        python check_requirements.py
        ;;
    *)
        echo "Usage: $0 {precompute|train|evaluate|lora|check} [options]"
        echo ""
        echo "Examples:"
        echo "  $0 check"
        echo "  $0 precompute --config config/linear_config.yaml"
        echo "  $0 train --config config/linear_config.yaml"
        echo "  $0 evaluate --checkpoint checkpoints/linear_connector_best.pt --config config/linear_config.yaml"
        exit 1
        ;;
esac
