#!/usr/bin/env bash
# Force-kill any hung Isaac Sim / IsaacLab python processes for the current user.
# Use this when Ctrl+C on teleop_se3_agent.py (or any other isaaclab script) doesn't
# actually exit -- the process gets stuck during Isaac Sim's own shutdown sequence
# and repeated SIGINT just re-triggers the (already-run) handler instead of killing it.

set -u

PATTERN='teleop_se3_agent\.py|verify_scene\.py|isaaclab2lerobot|policy_inference\.py|env_isaaclab/bin/python'

pids=$(pgrep -u "$(whoami)" -f -- "$PATTERN")

if [ -z "$pids" ]; then
    echo "No matching Isaac Sim / IsaacLab processes found."
    exit 0
fi

echo "Found processes:"
ps -o pid,etime,cmd -p $pids

echo "Sending SIGTERM..."
kill $pids 2>/dev/null
sleep 3

still_alive=$(pgrep -u "$(whoami)" -f -- "$PATTERN")
if [ -n "$still_alive" ]; then
    echo "Still alive, sending SIGKILL..."
    kill -9 $still_alive 2>/dev/null
    sleep 1
fi

remaining=$(pgrep -u "$(whoami)" -f -- "$PATTERN")
if [ -z "$remaining" ]; then
    echo "All cleared."
else
    echo "WARNING: some processes survived SIGKILL:"
    ps -o pid,etime,cmd -p $remaining
fi
