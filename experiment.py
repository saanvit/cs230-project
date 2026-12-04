import json
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
DEVICE = "cuda"
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False
MEAN, STD = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
basic = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
augment = transforms.Compose([transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(), basic])


def save(name, data):
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def split(data, shots, seed):
    rng, sample_rng = random.Random(2026), random.Random(seed)
    train, val = [], []
    for label in range(100):
        group = [i for i, y in enumerate(data.targets) if y == label]
        rng.shuffle(group)
        val.extend(group[:50])
        train.extend(sample_rng.sample(group[50:], 10)[:shots])
    assert not set(train) & set(val)
    return train, val


class Synthetic(Dataset):
    def __init__(self, indices):
        self.items = []
        for index in indices:
            with Image.open(ROOT / "pool" / f"{index:04d}.png") as image:
                self.items.append((image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR),
                                   index // 10))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, label = self.items[index]
        return augment(image), label


def generate(data):
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    from huggingface_hub import model_info
    pool = ROOT / "pool"
    pool.mkdir(exist_ok=True)
    if all((pool / f"{i:04d}.png").exists() for i in range(1000)):
        return
    revision = model_info("stable-diffusion-v1-5/stable-diffusion-v1-5").sha
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", revision=revision,
        torch_dtype=torch.float16, variant="fp16").to(DEVICE)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    save("generation.json", dict(model="stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision=revision, steps=20, guidance=7.5, size=512, torch=torch.__version__))
    for index in range(1000):
        path = pool / f"{index:04d}.png"
        if path.exists():
            continue
        prompt = "A clear photograph of a " + data.classes[index // 10].replace("_", " ")
        for attempt in range(10):
            seed = 100000 + index + 10000 * attempt
            result = pipe(prompt, num_inference_steps=20, guidance_scale=7.5,
                          generator=torch.Generator(device=DEVICE).manual_seed(seed))
            if not result.nsfw_content_detected or not result.nsfw_content_detected[0]:
                result.images[0].save(path)
                save(f"image-{index:04d}.json", dict(prompt=prompt, seed=seed))
                break
        if not path.exists():
            raise RuntimeError(f"Generation failed for {index}")
        print(f"GENERATED {index + 1}/1000", flush=True)
    del pipe
    torch.cuda.empty_cache()


def embed(data):
    from transformers import CLIPModel, CLIPProcessor
    from huggingface_hub import model_info
    cache = OUT / "embeddings.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    name = "openai/clip-vit-base-patch32"
    revision = model_info(name).sha
    model = CLIPModel.from_pretrained(name, revision=revision).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(name, revision=revision)
    needed = sorted(set(i for seed in range(3) for i in split(data, 10, seed)[0]))
    images = [ROOT / "pool" / f"{i:04d}.png" for i in range(1000)]
    features = []
    with torch.inference_mode():
        for start in range(0, len(images) + len(needed), 32):
            batch = []
            for index in range(start, min(start + 32, len(images) + len(needed))):
                if index < len(images):
                    with Image.open(images[index]) as image:
                        batch.append(image.convert("RGB"))
                else:
                    batch.append(Image.fromarray(data.data[needed[index - len(images)]]))
            inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
            values = model.get_image_features(**inputs)
            features.append(F.normalize(values, dim=-1).cpu())
        texts = processor(text=["A clear photograph of a " + n.replace("_", " ")
                                for n in data.classes], padding=True, return_tensors="pt").to(DEVICE)
        text_features = F.normalize(model.get_text_features(**texts), dim=-1).cpu()
    features = torch.cat(features)
    result = dict(syn=features[:1000], real={i: f for i, f in zip(needed, features[1000:])},
                  text=text_features, revision=revision)
    torch.save(result, cache)
    del model
    torch.cuda.empty_cache()
    return result


def select(features, train, labels, method, seed):
    chosen = []
    rng = random.Random(seed + 100)
    for label in range(100):
        ids = list(range(label * 10, (label + 1) * 10))
        if method == "random":
            chosen.extend(rng.sample(ids, 5))
            continue
        vectors = features["syn"][ids]
        quality = vectors @ features["text"][label]
        eligible = quality.argsort(descending=True)[:8].tolist()
        if method == "quality":
            chosen.extend(ids[i] for i in eligible[:5])
            continue
        references = []
        if method.startswith("anchored"):
            references = [features["real"][i] for i in train if labels[i] == label]
        selected = []
        for _ in range(5):
            diversity = torch.ones(10)
            if references:
                diversity = 1 - (vectors @ torch.stack(references).T).max(1).values
            score = 0.5 * (quality + 1) / 2 + 0.5 * diversity / 2
            best = max(eligible, key=lambda i: float(score[i]))
            eligible.remove(best)
            selected.append(ids[best])
            references.append(vectors[best])
        chosen.extend(selected)
    return chosen


def evaluate(model, loader):
    model.eval()
    predictions, targets, total_loss = [], [], 0.0
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            total_loss += F.cross_entropy(logits, labels.to(DEVICE), reduction="sum").item()
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
    return dict(accuracy=float(np.mean(np.array(predictions) == targets)),
                loss=total_loss / len(targets), predictions=predictions, targets=targets)


def train_run(data, features, shots, seed, method, epochs, tag):
    name = f"{tag}-{shots}shot-seed{seed}-{method}-{epochs}"
    if (OUT / f"{name}.json").exists():
        return json.loads((OUT / f"{name}.json").read_text())
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    train_ids, val_ids = split(data, shots, seed)
    selected = [] if method == "real" else select(features, train_ids, data.targets, method, seed)
    real_data = CIFAR100(ROOT / "data", train=True, transform=augment)
    loader = DataLoader(Subset(real_data, train_ids), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(Subset(data, val_ids), batch_size=256)
    synthetic_loader = DataLoader(Synthetic(selected), batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed + 20)) if selected else None
    model = resnet18(weights=None, num_classes=100)
    model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    model.to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    total_steps = epochs * len(loader)
    step = 0
    for epoch in range(epochs):
        model.train()
        synthetic_batches = iter(synthetic_loader) if selected else None
        real_loss_sum, correct = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss_real = F.cross_entropy(logits, labels)
            loss = loss_real
            if selected:
                try:
                    syn_images, syn_labels = next(synthetic_batches)
                except StopIteration:
                    synthetic_batches = iter(synthetic_loader)
                    syn_images, syn_labels = next(synthetic_batches)
                weight = 0.4 * step / (total_steps - 1) if method == "anchored_ramp" else 0.2
                loss = loss + weight * F.cross_entropy(model(syn_images.to(DEVICE)), syn_labels.to(DEVICE))
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            real_loss_sum += loss_real.item() * len(labels)
            step += 1
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            val = evaluate(model, val_loader)
            history.append(dict(epoch=epoch + 1, train_loss=real_loss_sum / len(train_ids),
                                train_accuracy=correct / len(train_ids),
                                validation_accuracy=val["accuracy"], validation_loss=val["loss"]))
            print(name, history[-1], flush=True)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    result = dict(name=name, shots=shots, seed=seed, method=method, epochs=epochs,
                  train_ids=train_ids, val_ids=val_ids, selected=selected, history=history,
                  validation=evaluate(model, val_loader))
    if tag == "final":
        test = CIFAR100(ROOT / "data", train=False, download=True, transform=basic)
        result["test"] = evaluate(model, DataLoader(test, batch_size=256))
    save(f"{name}.json", result)
    return result


def main():
    assert torch.cuda.is_available()
    data = CIFAR100(ROOT / "data", train=True, download=True, transform=basic)
    generate(data)
    features = embed(data)
    checks = [train_run(data, features, 5, 0, "real", e, "convergence") for e in (30, 60, 120)]
    epochs = max(checks, key=lambda r: r["validation"]["accuracy"])["epochs"]
    save("training-choice.json", dict(epochs=epochs, criterion="5-shot seed-0 validation accuracy",
                                    candidates=[(r["epochs"], r["validation"]["accuracy"]) for r in checks]))
    for shots in (5, 10):
        for seed in range(3):
            for method in ("real", "random", "quality", "synthetic_diversity", "anchored", "anchored_ramp"):
                train_run(data, features, shots, seed, method, epochs, "final")
    print("ALL EXPERIMENTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
