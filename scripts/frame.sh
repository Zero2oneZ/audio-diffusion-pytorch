#!/bin/bash
# frame.sh - Software header frames (ANSI-aware)

W=80

strip_ansi() { printf '%s' "$1" | sed 's/\x1b\[[0-9;]*m//g'; }
eq(){ printf '=%.0s' $(seq 1 $W); echo; }
ln(){ printf '+'; printf -- '-%.0s' $(seq 1 $((W-2))); printf '+\n'; }

# Get input
[ $# -gt 0 ] && TEXT="$*" || TEXT=$(cat)

eq
ln
while IFS= read -r line || [ -n "$line" ]; do
    clean=$(strip_ansi "$line")
    visible=${#clean}
    pad=$((W - 6 - visible))
    [ $pad -lt 0 ] && pad=0
    printf "|    %s%*s|\n" "$line" $pad ""
done <<< "$TEXT"
ln
eq
echo
