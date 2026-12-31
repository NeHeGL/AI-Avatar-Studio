#!/bin/sh
# Stops AI Avatar Studio on Linux: whatever is listening on its ports.
for p in 8765 8770 8771 8772 8773 8774 8775; do
    for pid in $(ss -ltnpH "sport = :$p" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do kill "$pid" 2>/dev/null; done
done
