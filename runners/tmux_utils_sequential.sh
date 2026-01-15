#!/bin/bash

# Shared tmux utilities for running experiments sequentially in detached sessions

start_detached_tmux_session() {
    local session_name="$1"
    local command="$2"
    
    # Check if the session already exists
    if tmux has-session -t "$session_name" 2>/dev/null; then
        echo "ERROR: Session '$session_name' already exists. Please kill it first or choose a different name."
        return 1
    fi
    
    echo "Creating detached tmux session: $session_name"
    # Wrap command to activate conda environment first
    local wrapped_command="source ~/miniforge3/etc/profile.d/conda.sh && conda activate st-benchmark && $command"
    
    # Create new DETACHED session (no exec, no attach)
    tmux new-session -d -s "$session_name" -c "$(pwd)" bash -c "$wrapped_command"
    
    if [ $? -eq 0 ]; then
        echo "Successfully started session: $session_name"
        return 0
    else
        echo "ERROR: Failed to start session: $session_name"
        return 1
    fi
}

wait_for_tmux_session() {
    local session_name="$1"
    local check_interval="${2:-60}"  # Check every 60 seconds by default
    
    echo "Waiting for session '$session_name' to complete..."
    echo "You can monitor progress with: tmux attach-session -t $session_name"
    
    # Wait while the session exists
    while tmux has-session -t "$session_name" 2>/dev/null; do
        sleep "$check_interval"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Session '$session_name' still running..."
    done
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Session '$session_name' has completed!"
}

run_sequential_experiments() {
    # Takes pairs of (session_name, command) as arguments
    local experiments=("$@")
    local num_experiments=$((${#experiments[@]} / 2))
    
    echo "=========================================="
    echo "Starting $num_experiments experiments sequentially"
    echo "Sessions will run in detached tmux sessions"
    echo "This script can be safely interrupted - sessions will continue running"
    echo "=========================================="
    echo ""
    
    for ((i=0; i<${#experiments[@]}; i+=2)); do
        local session_name="${experiments[i]}"
        local command="${experiments[i+1]}"
        local exp_num=$((i/2 + 1))
        
        echo ""
        echo "=========================================="
        echo "Experiment $exp_num/$num_experiments: $session_name"
        echo "=========================================="
        
        # Start the experiment
        start_detached_tmux_session "$session_name" "$command"
        
        if [ $? -ne 0 ]; then
            echo "ERROR: Failed to start experiment $exp_num. Stopping."
            return 1
        fi
        
        # Wait for it to complete
        wait_for_tmux_session "$session_name" 60
        
        echo "Completed experiment $exp_num/$num_experiments: $session_name"
    done
    
    echo ""
    echo "=========================================="
    echo "All experiments completed successfully!"
    echo "=========================================="
}

