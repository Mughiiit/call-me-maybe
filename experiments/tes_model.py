import json
from src.models import FunctionDefinition


with open("data/input/functions_definition.json") as f:
    raw = json.load(f)

for entry in raw:
    fn = FunctionDefinition(**entry)
    tps = {key: value.type for key, value in fn.parameters.items()}
    print(f"{fn.name}: {tps}")
