#!/bin/sh
# Folds the page and checks every view. PRODUCT_DEMO: a checkout of github.com/ccomkhj/product-demo.
cd "$(dirname "$0")" && uv run -q --project "$PRODUCT_DEMO" python "$PRODUCT_DEMO/scripts/stage_page.py" . && node "$PRODUCT_DEMO/scripts/check_page.mjs" .
