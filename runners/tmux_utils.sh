#!/bin/bash

# Shared tmux utilities for benchmark runners

ensure_tmux_session() {
    local session_name="$1"
    local command="$2"
    
    # Check if the session already exists
    if tmux has-session -t "$session_name" 2>/dev/null; then
        echo "WARNING: Session '$session_name' already exists!"
        echo "  To attach: tmux attach-session -t $session_name"
        echo "  To kill:   tmux kill-session -t $session_name"
        return 1
    fi
    
    echo "Creating DETACHED tmux session: $session_name"
    echo "  This session will survive VPN disconnections"
    echo "  To attach: tmux attach-session -t $session_name"
    echo "  To detach from attached session: Press Ctrl+B, then D"
    
    if [[ -n "$command" ]]; then
        # Wrap command to activate conda environment first
        local wrapped_command="source ~/miniforge3/etc/profile.d/conda.sh && conda activate st-benchmark && $command"
        # Create DETACHED session (no exec, no attach)
        tmux new-session -d -s "$session_name" -c "$(pwd)" bash -c "$wrapped_command"
    else
        tmux new-session -d -s "$session_name" -c "$(pwd)"
    fi
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully started detached session: $session_name"
        return 0
    else
        echo "✗ ERROR: Failed to start session: $session_name"
        return 1
    fi
} 