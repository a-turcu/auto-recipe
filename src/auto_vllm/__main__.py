import sys
from .scraper import scrape_recipe


def main():
    args = sys.argv[1:]
    if len(args) >= 3 and args[0] == "scrape":
        provider, model = args[1], args[2]
        recipe = scrape_recipe(provider, model)
        if recipe:
            print(recipe.to_serve_command())
        else:
            print("Recipe not found", file=sys.stderr)
            sys.exit(1)
    else:
        print("auto-vllm: recipe pipeline. Subcommands: scrape <provider> <model>")
