# Vercel inference service

The separate FastAPI deployment runs the 41-label classifier and retrieves reference text on each confirmed turn. MedGemma runs on the export machine. Its prompt depends only on the disease and numbered source sentences, so each selection can be cached independently of a user request. The workflow still checks the source ID and excerpt against the retrieved record. A missing selection causes abstention.

The portable runtime averages the selected symptoms’ MiniLM vectors, normalizes that query and ranks the five candidate records by cosine similarity. Ranking can differ from embedding the entire phrase with local Chroma. Free-text intake uses known terms, aliases and clarification rules. Guideline search uses BM25. The service has no MLX runtime or general-purpose generation endpoint.

## Rebuild

Use the full dataset, trained classifier, MiniLM cache and prepared MedGemma model described in the [local setup](../README.md#3-optional-enable-local-medgemma-ai-chat-apple-silicon). From the repository root, on an Apple silicon machine with GPU access, run the following in the activated Python environment.

```sh
stage=$(mktemp -d)
HF_HUB_OFFLINE=1 python -m deployment.export "$stage/assets"
python -m deployment.verify "$stage/assets"
sh deployment/package.sh "$stage"
(cd "$stage" && vercel deploy --project med-predict-rag --prod)
```

The export rejects a synthetic classifier. Verification compares probabilities and top labels against the original model across distinct training inputs, checks sources and tests retrieval. This measures implementation agreement only. Regenerate the complete bundle after changing the classifier, embeddings, prompts or source records.

Use a fresh staging directory for each deployment. The package contains source, exported decision trees, vectors, reference descriptions, selected excerpts and guideline chunks. Keep local secrets, patient records and raw model files outside the staging directory. The API is public. Use fictional examples only.

Check `/health` for `cached_excerpts`, the expected coverage and `synthetic_model: false`. Test `POST /agents/stream` with `{"symptoms":["itching","skin rash"],"confirm":true}` and verify a complete response with a sourced excerpt. Set the frontend production variable `BACKEND_API_URL` to the service origin without a trailing slash and redeploy the frontend when that origin changes.
