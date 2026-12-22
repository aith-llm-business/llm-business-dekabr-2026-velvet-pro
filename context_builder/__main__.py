import argparse
import json

from .builder import ContextBuilder, render

parser = argparse.ArgumentParser(description="Собрать контекст о потенциальном клиенте")
parser.add_argument("query")
parser.add_argument("--k", type=int, default=5)
parser.add_argument("--prompt", action="store_true", help="вывести текст для промпта вместо JSON")
args = parser.parse_args()
result = ContextBuilder().build(args.query, args.k)
print(render(result) if args.prompt else json.dumps(result, ensure_ascii=False, indent=2))
