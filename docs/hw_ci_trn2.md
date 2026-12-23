# Ephemeral `trn2.3xlarge` Spot CI for NKI Kernel Correctness

This repo includes a label-gated / merge-triggered GitHub Actions workflow
([`.github/workflows/hw-kernels.yml`](../.github/workflows/hw-kernels.yml)) that spins up an
ephemeral single-chip **`trn2.3xlarge` Spot** runner (1 Trainium2 chip: 8 physical NeuronCore-v3 /
4 LNC2 cores, 96 GB HBM, 128 GiB RAM), executes NKI kernel unit tests on real silicon via
`USMITH_NKI_DEVICE=1` ([`engines/conftest.py`](../engines/conftest.py)), and terminates the
instance immediately afterward.

## Cost profile

- `trn2.3xlarge` Spot: ~\$0.90/hr (billed per second, 60s min) → **~\$0.08–\$0.23 per run**
  (5–15 min), or **\$2–\$20/month** depending on PR volume, plus ~\$2–\$5/month for a pre-baked
  EBS AMI snapshot.
- Safety layers against runaway spend:
  1. Unlabeled PRs skip EC2 launch completely (add the `hw-test` label to opt in).
  2. `detect-changes` runs on `ubuntu-latest` first and skips EC2 if no engine kernel files changed.
  3. `run-kernels` has a 30-minute timeout, `stop-runner` runs `if: always()` with a redundant
     `aws ec2 terminate-instances`, and the instance arms `sudo shutdown -P +45` at boot.

## One-time AWS setup

### 1. Check region availability & Spot price

`trn2.3xlarge` is available in select regions (e.g. `sa-east-1`, `ap-southeast-4`, `ap-south-2`):

```bash
aws ec2 describe-spot-price-history \
  --region sa-east-1 \
  --instance-types trn2.3xlarge \
  --product-descriptions "Linux/UNIX" \
  --max-items 5
```

### 2. Pre-bake a fast Neuron DLAMI (recommended)

Boot a single `trn2.3xlarge` from the latest **AWS Deep Learning AMI Neuron (Ubuntu 24.04)**,
install the repo's lightweight test deps into the Neuron PyTorch venv so CI doesn't burn minutes
downloading wheels on every run, then snapshot it into an AMI (`TRN2_AMI_ID`):

```bash
# On the temporary Neuron DLAMI instance:
VENV_DIR="$(ls -d /opt/aws_neuronx_venv_pytorch_* | sort -V | tail -n 1)"
"$VENV_DIR/bin/pip" install pytest ml_dtypes safetensors sympy tokenizers transformers pyyaml pydantic aiohttp
# Ensure no stale actions-runner config exists, then stop instance and Create Image (AMI).
```

### 3. Create the GitHub OIDC IAM role (no static AWS keys)

1. In IAM → Identity Providers, add `https://token.actions.githubusercontent.com` (audience
   `sts.amazonaws.com`) if not already present.
2. Create an IAM role (e.g. `usmith-neuron-hw-ci`) with trust policy restricted to this repo:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Federated": "arn:aws:iam::<ACCOUNT_ID>:oidc-provider/token.actions.githubusercontent.com" },
      "Action": "sts:AssumeRoleWithWebIdentity",
      "Condition": {
        "StringEquals": { "token.actions.githubusercontent.com:aud": "sts.amazonaws.com" },
        "StringLike": { "token.actions.githubusercontent.com:sub": "repo:jlonge4/usmith-neuron:*" }
      }
    }
  ]
}
```

3. Attach least-privilege EC2 permissions for `machulav/ec2-github-runner@v2`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ec2:RunInstances",
        "ec2:TerminateInstances",
        "ec2:DescribeInstances",
        "ec2:DescribeInstanceStatus",
        "ec2:CreateTags"
      ],
      "Resource": "*"
    }
  ]
}
```

*(If you attach an instance profile via `TRN2_IAM_INSTANCE_PROFILE`, also grant `iam:PassRole` on
that profile's role.)*

### 4. Configure GitHub repository variables & secret

In **Settings → Secrets and variables → Actions**:

| Kind | Name | Value |
|---|---|---|
| Secret | `GH_RUNNER_PAT` | Fine-grained PAT scoped to `jlonge4/usmith-neuron` with **Administration: Read and write** (for JIT runner registration) |
| Variable | `AWS_HW_CI_ROLE_ARN` | `arn:aws:iam::<ACCOUNT_ID>:role/usmith-neuron-hw-ci` |
| Variable | `AWS_HW_CI_REGION` | e.g. `sa-east-1` |
| Variable | `TRN2_AMI_ID` | Pre-baked Neuron DLAMI ID (`ami-...`) |
| Variable | `TRN2_SUBNET_ID` | Public subnet (or private subnet with NAT) in a `trn2.3xlarge` AZ |
| Variable | `TRN2_SECURITY_GROUP_ID` | Security group allowing outbound HTTPS (443) only (no inbound ports needed) |
| Variable *(optional)* | `TRN2_NEURON_VENV` | Override Neuron venv path (auto-detected if omitted) |
| Variable *(optional)* | `TRN2_IAM_INSTANCE_PROFILE` | Optional EC2 instance profile name |

## Running locally on any Trn2 host

The exact same entrypoint runs interactively on any `trn2.3xlarge` or `trn2.48xlarge`:

```bash
python scripts/run_hw_kernels.py --engines deepseek --device --compile-smoke
python scripts/run_hw_kernels.py --engines all --device
```
