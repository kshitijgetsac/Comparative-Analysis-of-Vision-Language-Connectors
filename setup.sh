#!/bin/bash
# Simple setup script - fixes all the path issues

echo "================================================"
echo "MULTIMODAL LLM PROJECT - SETUP"
echo "================================================"
echo ""

# Get project directory
PROJECT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
echo "Project directory: $PROJECT_DIR"

# Add to PYTHONPATH for this session
export PYTHONPATH="${PYTHONPATH}:${PROJECT_DIR}"
echo "PYTHONPATH set: $PYTHONPATH"
echo ""

# Check if we should add to shell profile
echo "Do you want to add PYTHONPATH to your shell profile? (y/n)"
echo "This will make it permanent so you don't have to set it every time."
read -r response

if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
    # Detect shell
    if [ -n "$ZSH_VERSION" ]; then
        SHELL_RC="$HOME/.zshrc"
    elif [ -n "$BASH_VERSION" ]; then
        SHELL_RC="$HOME/.bash_profile"
    else
        SHELL_RC="$HOME/.profile"
    fi
    
    # Add to shell profile
    echo "" >> "$SHELL_RC"
    echo "# Multimodal LLM Project" >> "$SHELL_RC"
    echo "export PYTHONPATH=\"\${PYTHONPATH}:${PROJECT_DIR}\"" >> "$SHELL_RC"
    
    echo "✓ Added to $SHELL_RC"
    echo "  Restart your terminal or run: source $SHELL_RC"
else
    echo "Skipped. You'll need to run this each time:"
    echo "  export PYTHONPATH=\"\${PYTHONPATH}:$(pwd)\""
fi

echo ""
echo "================================================"
echo "NEXT STEPS:"
echo "================================================"
echo ""
echo "1. Check requirements:"
echo "   python check_requirements.py"
echo ""
echo "2. Precompute features (30-45 min):"
echo "   python scripts/precompute_features.py --split both"
echo ""
echo "3. Train Linear connector (2-3 hours):"
echo "   python scripts/train_connector.py --config config/linear_config.yaml"
echo ""
echo "See START_HERE.md for complete instructions!"
echo ""
