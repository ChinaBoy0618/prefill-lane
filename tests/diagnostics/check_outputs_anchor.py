import sys

text = open(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/outputs.py", encoding="utf-8"
).read()
needle = "    ec_connector_output: ECConnectorOutput | None = None"
print("count:", text.count(needle))
print("has-any:", needle in text)
# check what precedes line 305
lines = text.splitlines(keepends=True)
print("line304:", repr(lines[303]))
print("line305:", repr(lines[304]))
