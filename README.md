# LLM QA System

This project answers questions about your own documents. You upload PDFs, Word files, text or Markdown in the browser, ask questions, and every answer is checked for hallucinations against the passages it came from. It also comes with an evaluation suite so you can measure how good the answers really are.

I built the retrieval part from scratch instead of using LangChain or a vector database. Chunking, embeddings, search and prompting are all plain Python with the OpenAI SDK and numpy, so you can read through the whole pipeline in a few minutes and see exactly what happens to a question.

## How it works

Nothing gets trained on your documents. Instead, every file in `data/docs` is read when it is uploaded and split along its sections and paragraphs, and the model only sees the most relevant pieces at the moment you ask a question. That is also what makes hallucinations checkable, because every answer can be compared with the exact text the model was given.

PDF and Word files are turned into text first, and Word headings are kept so they can be used for chunking. Each chunk stays under 800 characters and starts with the document title and section heading, so a line like "250 euros a night in Paris" still knows it came from the hotel part of the travel policy. Neighbouring chunks share their last sentence or two, so nothing gets lost at the edges. The chunks are embedded with `text-embedding-3-large` and saved to the `index` folder. When you upload or remove a file only the new text gets embedded, so adding one document to a big library stays quick and cheap.

When you ask a question, the system searches two ways at once. Embedding search finds chunks that mean the same thing as your question, and BM25 keyword search finds chunks that contain the exact words, which matters for things like product names, numbers and acronyms. The two rankings are merged with reciprocal rank fusion, and the top four chunks go to `gpt-6.2-astra` together with your question. The model is told to answer only from those chunks, cite the file it used, and say "I don't know based on the provided documents." when the answer isn't there.

## Evaluation

The file `data/eval_set.jsonl` has 23 test questions. Each one has a reference answer and the document that should answer it. Four of them can't be answered from the documents at all, so they check that the system admits it doesn't know instead of making something up. Seven are harder questions that need a bit of reasoning, like working out a price for three users or combining the flight rules with the Tokyo hotel cap.

For every question the suite checks whether the right document was retrieved, how close the answer is to the reference, and then asks a judge model to score correctness and faithfulness from 1 to 5. Faithfulness is the hallucination check: it asks whether every claim in the answer is backed by the retrieved text. An answerable question passes when both scores are 4 or higher, and an unanswerable one passes when the system says it doesn't know.

Here is the latest run with `gpt-6.2-astra` answering and judging, hybrid search on and top 4 chunks. All 23 questions passed. The right document was retrieved every time and always ranked first. Average correctness was 4.79 out of 5 and faithfulness was a perfect 5. All four unanswerable questions were correctly refused, and no answerable question was wrongly refused. Answers took about 2.6 seconds each.

Every run writes a readable report and a JSON file to the `reports` folder, with a section explaining any failures.

## Running it

The easiest way is Docker, because it works the same on Windows, macOS and Linux, on both Intel and Apple Silicon machines. You only need Docker installed and an OpenAI key.

```bash
echo "OPENAI_API_KEY=your_key_here" > .env
docker compose up --build
```

Then open http://localhost:8000 in your browser. The first start takes a few seconds longer because the app builds its search index. Uploaded documents and the index live in Docker volumes, so they survive restarts and rebuilds. Run `docker compose down -v` if you ever want to start over with only the sample documents.

Your `.env` file never goes into the image. Docker reads it when the container starts.

## The web interface

On the left is your document library. Drag files anywhere onto the page or click the upload box. PDF, Word (.docx), .txt and .md files up to 25 MB each are supported, and a file is ready to ask about as soon as it shows up in the list. Scanned PDFs that are only images have no text to read, so they need OCR first and the page will tell you so. You can remove any document, including the samples, with the bin icon.

On the right is the chat. Type a question, press Enter, and the answer comes back with the source file highlighted. Under every answer you can open the passages the model was given.

### Hallucination check

With the check switched on, every answer goes through a second pass. A grader model reads the same passages, goes through the answer claim by claim, and labels it grounded, partly supported or not supported. Anything it could not find in the sources is listed right under the answer. When the assistant says the documents don't cover something, that is shown too, since refusing is the right behaviour there.

### Test my documents

This button runs a full evaluation on whatever you have uploaded. It picks passages spread across your documents, writes a question and the correct answer for each one, and adds a few questions on the same topics that your documents do not answer. Then it asks every question, grades each answer for correctness and faithfulness, and opens a report. The report shows the pass rate, how many answers look like hallucinations, whether out of scope questions were refused, and the full answer and grading for every question, so you can see exactly where it went wrong.

The status pill in the corner tells you whether the app is ready. If something is wrong at startup, for example a missing API key or no internet, the page shows the reason and keeps checking until the app recovers.

## Kubernetes

The `k8s` folder has everything needed to run it on a cluster: a namespace, a config map with the settings, a persistent volume for documents and the index, a deployment, and a service. The first time it starts, the sample documents are copied onto the volume, and after that your uploads stay there across restarts. The API key is kept in a Kubernetes secret that you create from your `.env` file, so it never ends up in the manifests.

On a local cluster with minikube:

```bash
minikube start
docker build -t llm-qa-system:0.4.0 .
minikube image load llm-qa-system:0.4.0
kubectl apply -k k8s
kubectl -n llm-qa create secret generic llm-qa-secrets --from-env-file=.env
kubectl -n llm-qa rollout status deployment/llm-qa-system
kubectl -n llm-qa port-forward svc/llm-qa-system 8000:80
```

Then open http://localhost:8000. Kubernetes only sends traffic to a pod once its index is loaded, and it restarts pods that stop answering. If a pod can't reach OpenAI when it starts, it keeps retrying on its own instead of staying broken.

The deployment runs one pod because the volume can only be attached to one node at a time. To run several pods, use storage that many nodes can share, such as NFS or a cloud file store, and raise the replica count.

For a cloud cluster, push the image to your registry and change the `image` line in `k8s/deployment.yaml`. To build one image that works on both Intel and ARM machines:

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t your-registry/llm-qa-system:0.4.0 --push .
```

## Running without Docker

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
echo "OPENAI_API_KEY=your_key_here" > .env
uvicorn api:app --reload
```

There is also a command line:

```bash
python -m qa ingest
python -m qa ask "How many vacation days do I get?"
python -m qa ask --sources "What is the hotel limit in Paris?"
python -m qa chat
python -m qa eval
python -m qa eval --min-pass-rate 0.9
```

Ingest builds the index by hand. Ask answers one question, and adding `--sources` shows which chunks were used. Chat lets you keep asking questions. Eval runs the test set, and with `--min-pass-rate` it exits with an error when quality drops below the number you give it, which is handy in CI. The API documentation is at http://localhost:8000/docs.

## Tests

```bash
pytest
```

There are 96 tests and they run in under a second. They cover PDF and Word parsing, uploads and deletes, the hallucination check, the test generator and the whole API. They use fake embeddings and a fake model, so they don't need an API key and don't cost anything.

## Settings

Everything can be changed in `.env` without touching the code. `QA_CHAT_MODEL` and `QA_JUDGE_MODEL` pick the answering and grading models, and both default to `gpt-6.2-astra`. `QA_EMBED_MODEL` defaults to `text-embedding-3-large`. `QA_CHUNK_SIZE` is the maximum chunk length in characters and defaults to 800, with `QA_CHUNK_OVERLAP` at 150. `QA_TOP_K` controls how many chunks reach the model and defaults to 4. Set `QA_HYBRID=false` to use embedding search only, which is useful for comparing the two. `QA_AUTO_INGEST=false` stops the server from building the index on startup. `QA_TEMPERATURE` is left unset on purpose, because the newer GPT 5 and GPT 6 models only accept their default temperature.

If you change the embedding model, run ingest again. The app notices when the index and the setting don't match and tells you, instead of quietly returning bad results.

## Project layout

The `qa` folder holds the actual code. `loaders.py` reads PDF, Word and text files, `chunking.py` splits them, `keyword.py` is the BM25 search, `store.py` is the vector store and hybrid search, `llm.py` talks to OpenAI, `rag.py` puts the pipeline together, `evaluation.py` runs the test set and writes reports, `checks.py` is the hallucination check, and `autotest.py` writes test questions from your own documents. The command line lives in `qa/__main__.py`, the API in `api.py`, and the web interface in `static`. The Docker setup is in `Dockerfile` and `docker-compose.yml`, and the Kubernetes manifests are in `k8s`. Tests are in `tests`.

## Sample data

Corvane and its product Tallyleaf are made up. The three documents in `data/docs` are just demo content. To use your own, upload them in the browser and click Test my documents to see how well it does on them. You can also drop files into `data/docs` when running without Docker.
