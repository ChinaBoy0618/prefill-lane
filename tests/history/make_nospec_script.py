#!/usr/bin/env python3
"""Create the no-spec variant of a canary start script on the 760 host."""
src = "/tmp/lane-staging/start_p42t_gpu5.sh"
dst = "/tmp/lane-staging/start_p42t_nospec.sh"
s = open(src).read()
i = s.find("--speculative-config")
assert i != -1
# Drop from the flag to the end of its line (including the trailing " \").
line_end = s.index("\n", i)
s2 = s[:i] + s[line_end + 1:]
open(dst, "w").write(s2)
print("nospec ok:", "speculative" not in s2)
