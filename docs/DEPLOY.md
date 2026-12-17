# Deploying

Pick **one** cloud. Both options run the same container, scale to zero, and keep the API key in the
platform's secret store, never in the image or the repo.

**Before anything else, set a budget alert.**

---

## Option A: Google Cloud Run

One-time setup (needs your Google account and a billing account):

```powershell
gcloud auth login
gcloud projects create vehicle-recall-rag-<suffix>
gcloud config set project vehicle-recall-rag-<suffix>
# Link billing in the console, then create a budget alert (Billing > Budgets & alerts), e.g. $10/month.
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Store the Anthropic key as a secret (skip this to deploy the offline extractive backend):

Easiest: Cloud Console > Security > Secret Manager > Create secret, name `anthropic-api-key`, paste the key.
Or from PowerShell 7 (the key is prompted for, so it stays out of shell history):

```powershell
Read-Host -AsSecureString "Key" | ConvertFrom-SecureString -AsPlainText | gcloud secrets create anthropic-api-key --data-file=-
```

Deploy from source (Cloud Build builds the Dockerfile for you):

```powershell
gcloud run deploy vehicle-recall-rag `
  --source . `
  --region us-central1 `
  --allow-unauthenticated `
  --memory 2Gi --cpu 1 `
  --min-instances 0 --max-instances 2 `
  --set-env-vars LLM_PROVIDER=anthropic `
  --set-secrets ANTHROPIC_API_KEY=anthropic-api-key:latest
```

Grant the runtime service account access to the secret if the deploy says so
(`roles/secretmanager.secretAccessor`). The command prints the public URL; the UI is at `/ui`.

`--max-instances 2` caps cost if the link gets shared. Remove `--allow-unauthenticated` to keep it private.

---

## Option B: Azure Container Apps

```powershell
az login
az group create -n vehicle-recall-rag -l eastus
# Create a budget in Cost Management for the subscription, e.g. $10/month.
az containerapp up `
  --name vehicle-recall-rag `
  --resource-group vehicle-recall-rag `
  --source . `
  --ingress external --target-port 8080 `
  --env-vars LLM_PROVIDER=anthropic
az containerapp secret set -n vehicle-recall-rag -g vehicle-recall-rag --secrets anthropic-api-key=<paste-key>
az containerapp update -n vehicle-recall-rag -g vehicle-recall-rag `
  --set-env-vars ANTHROPIC_API_KEY=secretref:anthropic-api-key `
  --min-replicas 0 --max-replicas 2 --cpu 1 --memory 2Gi
```

---

## After deploying
1. Open `<url>/health`, then `<url>/ui`, and ask a few golden questions by hand.
2. Put the URL in the README (Demo section).
3. Tear down when you're done demoing: `gcloud run services delete vehicle-recall-rag` or
   `az group delete -n vehicle-recall-rag`.
