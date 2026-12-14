#!/usr/bin/env python3
"""Create the eager variant of a canary start script on the 760 host."""
src = "/tmp/lane-staging/start_p42t_gpu5.sh"
dst = "/tmp/lane-staging/start_p42t_eager.sh"
s = open(src).read()
needle = "--compilation-config"
i = s.find(needle)
assert i != -1
# Replace the whole quoted flag up to the trailing line continuation.
j = s.index("\\", i)          # first backslash after the quoted value
s2 = s[:i] + "--enforce-eager " + s[j:]
open(dst, "w").write(s2)
print("eager script written; check:", "--enforce-eager" in s2)
