"""ArtEngine: the class the app calls. This is the file you implement.

app.py calls ArtEngine and only displays what you return. Implement the
methods marked TODO(student). Training, Optuna searches, and experiments
belong in notebooks/; save the results to student/checkpoints/, and load
them here to run inference.

REQUIRED — Part 1 and Part 2:
  analyze_subject, stylize, generate, model_card, describe_device

REQUIRED — Part 3: implement at least one feature from the menu.
Additional features are optional. You may leave unselected features as
placeholders that raise NotImplementedError.
  A  encode_image, decode_image          Compact Gallery
  B  match_style                         Semantic Curator
  C  match_vibe                          Vibe Matcher
  D  advise_styles                       Style Advisor
  E  custom_feature                      your own approved proposal

Features B, C, and D only choose a painting. The UI then calls generate()
with the painting the user selected, so the Generate path stays in one place.

The painting gallery is in materials/styles/ at the repository root.
Photo datasets are not included; see DATA.md for where to download them.
Listing the gallery files is not a model.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PIL import Image

# Below this top-1 probability the Subject tab warns that the photo may be outside the 37 breeds.
LOW_CONFIDENCE = 0.5

# analyzer_model.py sits next to this file; make it importable however the app starts.
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # torch is needed once a trained model is loaded
    import torch
except ImportError:  # pragma: no cover
    torch = None


def find_materials() -> Path:
    """Locate the shared materials folder. This does not load a network."""
    here = Path(__file__).resolve().parent
    candidates = [
        Path(os.environ["ART_STUDIO_MATERIALS"]) if os.environ.get("ART_STUDIO_MATERIALS") else None,
        here / "materials",
        here.parent / "materials",
    ]
    for path in candidates:
        if path is not None and (path / "styles").is_dir():
            return path
    raise FileNotFoundError(
        "Could not find materials/styles. Keep student/ next to materials/ at the "
        "repository root, or set ART_STUDIO_MATERIALS to the materials folder."
    )


class ArtEngine:
    def __init__(self, materials_dir: Path | None = None):
        self.materials = Path(materials_dir) if materials_dir else find_materials()
        manifest = self.materials / "styles" / "manifest.json"
        self.styles = json.loads(manifest.read_text(encoding="utf-8"))
        for item in self.styles:
            item["path"] = str(self.materials / "styles" / item["file"])
        # The file name is the stable painting identifier used by the UI.
        self.style_by_file = {item["file"]: item for item in self.styles}
        # Save trained weights and settings here from your notebooks and load
        # them below. Both folders are ignored by git.
        self.checkpoint_dir = Path(__file__).resolve().parent / "checkpoints"
        # Feature A writes saved items here.
        self.gallery_dir = Path(__file__).resolve().parent / "outputs" / "gallery"
        self.device = self._pick_device()
        # Part 1: the analyzer the scripts in notebooks/ promoted to analyzer_final.pt.
        self.analyzer, self.analyzer_ckpt, self.analyzer_tf = None, None, None
        self._load_analyzer()

        # PLACEHOLDER so the sidebar can draw before your experiments exist.
        # Replace it with the baseline you chose by visual inspection, and
        # describe your enhancement. The UI only reads this dictionary.
        self.style_policy = {
            "status": "placeholder",
            "baseline": {
                # None means "not chosen yet"; the UI shows placeholder numbers.
                "steps": None,
                "size": 256,
                "content_weight": None,
                "style_weight": None,
                "content_layer": None,
                "style_layer_weights": {},
                "optimizer": None,
            },
            "enhancement": {
                "name": "your_method_name",
                # Set True only if your enhancement runs a search; the UI then
                # shows a trials control and passes trials= to generate().
                "uses_search": False,
                "trials": None,
            },
        }
        # Part 2: the frozen baseline and enhancement written by notebooks/06 and 09.
        policy_path = self.checkpoint_dir / "style_policy.json"
        if policy_path.exists():
            saved = json.loads(policy_path.read_text())
            self.style_policy["status"] = saved.get("status", "frozen")
            self.style_policy["baseline"].update(saved.get("baseline", {}))
            self.style_policy["enhancement"].update(saved.get("enhancement", {}))
        self._style_transfer = None   # VGG-19 is loaded on first use
        self._scorers = None
        self.artist_by_title = {item["title"]: item["artist"] for item in self.styles}
        self.artist_by_title.update({item["file"]: item["artist"] for item in self.styles})

    # ------------------------------------------------------------------
    # REQUIRED — Parts 1 and 2
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_device():
        if torch is None:
            return None
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _load_analyzer(self) -> None:
        path = self.checkpoint_dir / "analyzer_final.pt"
        if torch is None or not path.exists():
            return
        from analyzer_model import eval_transform, load_analyzer
        self.analyzer, self.analyzer_ckpt = load_analyzer(path, self.device)
        self.analyzer_tf = eval_transform(self.analyzer_ckpt.get("img_size", 224))

    def describe_device(self) -> str:
        """One line for the sidebar, for example 'cuda — GPU name (10.0 GiB)'."""
        if self.device is None:
            return "torch not installed"
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            return f"cuda — {props.name} ({props.total_memory / 2**30:.1f} GiB)"
        return self.device.type

    def model_card(self) -> dict:
        """Sentences for the Models tab.

        Required keys:
          subject: the checkpoint the analyzer loads and what it predicts
          style: the style-transfer method and its baseline settings
          features: dict from menu letter to one sentence, for example
                    {"B": "CLIP ViT-B-32 retrieval over 20 paintings"}.
                    At least one entry is required for Part 3.
        """
        pending = "Not implemented yet."
        subject = pending
        if self.analyzer_ckpt is not None:
            ck = self.analyzer_ckpt
            kind = (f"hierarchical species + {len(ck['classes'])}-breed" if ck.get("num_species")
                    else f"{len(ck['classes'])}-breed")
            subject = (f"ResNet-18 {kind} classifier on Oxford-IIIT Pet ({ck['name']}, "
                       f"last {ck.get('unfreeze_blocks', 0)} block(s) trained, "
                       f"val acc {ck['best']['val_acc']:.1%}) — checkpoints/analyzer_final.pt")
        style = pending
        b = self.style_policy.get("baseline", {})
        if b.get("style_weight") is not None:
            style = (f"Gatys style transfer on frozen VGG-19 (forward hooks), content {b.get('content_layer')}, "
                     f"style layers {', '.join(b.get('style_layer_weights', {}))}; baseline content weight "
                     f"{b['content_weight']:g}, style weight {b['style_weight']:g}, {b['steps']} L-BFGS steps at "
                     f"{b['size']} px, initialised from the photo.")
            e = self.style_policy.get("enhancement", {})
            if "multipliers" in e:
                style += (f" Enhanced: style weight x {e['multipliers']}, outputs ranked by an artist classifier "
                          f"(ResNet-18) under a content-similarity floor (delta {e['delta']}).")
        return {"subject": subject, "style": style, "features": {}}

    def analyze_subject(self, image: Image.Image) -> dict:
        """REQUIRED. Part 1. Classify one photo with your saved classifier.

        Class names come from your own dataset. The assignment mentions
        architecture, landscape, pet, and portrait as examples; your task
        may use other classes.

        Return at least:
          label: str, the predicted class name from your dataset
          confidence: float in [0, 1], or None if your method has no score
          detail: one sentence naming the checkpoint

        Optional keys the UI displays when present:
          scores: dict[str, float], one value in [0, 1] per class
          labels: list of {"name": str, "score": float} for multi-label output;
                  the UI lists every entry
          hierarchy: list of {"level": str, "label": str, "confidence": float},
                  broad level first, for hierarchical output
          rejected: bool and reason: str, only if your extension rejects inputs

        The default display is single-label. To show another output form,
        return the optional keys above, or extend _show_subject in app.py.
        """
        if self.analyzer is None:
            raise ValueError("No analyzer checkpoint at student/checkpoints/analyzer_final.pt. "
                             "Run the Part 1 scripts in notebooks/ first.")
        from analyzer_model import joint_breed_probs
        ck = self.analyzer_ckpt
        classes, soc, species_names = ck["classes"], ck["species_of_class"], ck["species_names"]
        x = self.analyzer_tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.analyzer(x)
            if "species" in out:
                probs = joint_breed_probs(out["breed"], out["species"], soc)[0].cpu()
                p_species = out["species"].softmax(1)[0].cpu()
            else:
                probs = out["breed"].softmax(1)[0].cpu()
                # Flat model: a species' probability is the sum over its breeds.
                idx = torch.as_tensor(soc)
                p_species = torch.zeros(len(species_names)).index_add_(0, idx, probs)
        top = probs.topk(min(5, len(classes)))
        best = int(top.indices[0])
        sp = int(p_species.argmax())
        return {
            "label": classes[best],
            "confidence": float(top.values[0]),
            "detail": (f"ResNet-18, {ck['name']} — checkpoints/analyzer_final.pt"
                       + (f". Low confidence: the photo may not show one of the {len(classes)} breeds "
                          f"this model knows (it always answers with one of them)."
                          if float(top.values[0]) < LOW_CONFIDENCE else "")),
            "scores": {classes[int(i)]: float(v) for v, i in zip(top.values, top.indices)},
            "hierarchy": [
                {"level": "Species", "label": species_names[sp], "confidence": float(p_species[sp])},
                {"level": "Breed", "label": classes[best], "confidence": float(top.values[0])},
            ],
        }

    def stylize(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        steps: int = 300,
        content_weight: float = 1.0,
        style_weight: float = 1.0,
        size: int = 256,
        progress=None,
        style_name: str = "",
        **kwargs,
    ) -> dict:
        """REQUIRED. One Gatys transfer with the weights you are given.

        The UI calls this for a manual-weight paint, which is how you explore
        weights before choosing your baseline. Do not run a search here.
        `progress(step, total)` moves the bar when you call it.

        Return:
          image: PIL.Image
          style_name, content_weight, style_weight, steps, size, seconds
          content_loss, style_loss (floats), optimizer (str)
        """
        res = self._st().run(content_image, style_image,
                             self._style_config(steps, content_weight, style_weight, size), progress=progress)
        return self._style_result(res, style_name)

    def generate(
        self,
        content_image: Image.Image,
        style_image: Image.Image,
        mode: str = "enhanced",
        steps: int | None = None,
        size: int | None = None,
        progress=None,
        style_name: str = "",
        **kwargs,
    ) -> dict:
        """REQUIRED. Part 2, the Generate button.

        mode "baseline": paint once with the baseline you chose by visual
                         inspection (stored in self.style_policy).
        mode "enhanced": your classifier-guided enhancement of that baseline.

        The UI passes trials=<int> in kwargs only when
        style_policy["enhancement"]["uses_search"] is True. A search is
        allowed but not required.

        For the final evaluation, freeze this procedure and its settings
        first. Only adjustments your method makes automatically, and that
        you established during development, may vary per image.

        Return everything stylize returns, plus:
          mode: "enhanced", "baseline", or "baseline_fallback"
          fallback_reason: "" when you did not fall back
        Add any extra keys the caption should show (classifier score, trials).
        """
        base = self.style_policy["baseline"]
        if base.get("style_weight") is None:
            raise ValueError("No frozen baseline yet: run notebooks/06_style_dev_grid.py --freeze.")
        steps = steps or base["steps"]
        size = size or base["size"]
        cfg = self._style_config(steps, base["content_weight"], base["style_weight"], size)
        reason = ""
        if mode == "enhanced":
            enh = self.style_policy["enhancement"]
            artist = self.artist_by_title.get(style_name)
            scorers = self._get_scorers()
            if "multipliers" not in enh:
                reason = "no frozen enhancement"
            elif scorers is None:
                reason = "classifier checkpoints missing"
            elif artist is None:
                reason = "painting not in the gallery"
            else:
                from style_enhance import candidate_multipliers, enhance
                ms = candidate_multipliers(enh["multipliers"], kwargs.get("trials"))
                res = enhance(self._st(), scorers, content_image, style_image, artist, cfg, ms,
                              enh["delta"], progress=progress)
                out = self._style_result(res, style_name)
                out.update({"mode": "enhanced", "fallback_reason": "",
                            "chosen_multiplier": res["chosen_multiplier"], "trials": res["trials"],
                            "artist_prob": round(res["artist_prob"], 3),
                            "baseline_artist_prob": round(res["baseline_artist_prob"], 3),
                            "content_sim": round(res["content_sim"], 3)})
                return out
        res = self._st().run(content_image, style_image, cfg, progress=progress)
        out = self._style_result(res, style_name)
        out.update({"mode": "baseline_fallback" if reason else "baseline", "fallback_reason": reason})
        return out

    # ---- Part 2 helpers ------------------------------------------------
    def _st(self):
        if self._style_transfer is None:
            from style_transfer import GatysStyleTransfer
            self._style_transfer = GatysStyleTransfer(self.device)
        return self._style_transfer

    def _get_scorers(self):
        if self._scorers is None:
            a, b = self.checkpoint_dir / "artist_classifier.pt", self.checkpoint_dir / "analyzer_final.pt"
            if a.exists() and b.exists():
                from style_enhance import Scorers
                self._scorers = Scorers(a, b, self.device)
        return self._scorers

    def _style_config(self, steps, content_weight, style_weight, size):
        from style_transfer import DEFAULT_CONTENT_LAYER, DEFAULT_STYLE_LAYERS, StyleConfig
        base = self.style_policy["baseline"]
        return StyleConfig(size=int(size), steps=int(steps), content_weight=float(content_weight),
                           style_weight=float(style_weight),
                           content_layer=base.get("content_layer") or DEFAULT_CONTENT_LAYER,
                           style_layer_weights=base.get("style_layer_weights") or dict(DEFAULT_STYLE_LAYERS),
                           init=base.get("init", "content"), tv_weight=base.get("tv_weight", 0.0))

    @staticmethod
    def _style_result(res: dict, style_name: str) -> dict:
        c = res["config"]
        return {"image": res["image"], "style_name": style_name, "content_weight": c["content_weight"],
                "style_weight": c["style_weight"], "steps": c["steps"], "size": c["size"],
                "seconds": round(res["seconds"], 2), "content_loss": res["content_loss"],
                "style_loss": res["style_loss"], "optimizer": "L-BFGS"}

    # ------------------------------------------------------------------
    # PART 3 — implement at least one feature. Additional features are
    # optional. Unselected features may stay as placeholders.
    # ------------------------------------------------------------------

    def encode_image(self, image: Image.Image, source: dict) -> dict:
        """Feature A, Compact Gallery. Encode with your autoencoder and save.

        `source` describes the original file:
          name: str, size_bytes: int (the original file's size on disk),
          format: str (for example "JPEG"), digest: str, origin: "upload" or "sample"

        Write the compact representation to a file under self.gallery_dir
        (create the folder if needed), one file per saved item.

        Return a saved item:
          path: str, the file you wrote; the UI measures its real size on disk
          original_bytes: int, copied from source["size_bytes"]
          name: str, a label for the gallery list
          detail: str, one sentence (latent shape, quantization, and so on)

        The comparison is the actual saved file size against the original
        file size, not the size of a tensor in memory.
        """
        # TODO(student): only if you implement Feature A.
        raise NotImplementedError("encode_image")

    def decode_image(self, item: dict) -> Image.Image:
        """Feature A. Load a saved item from disk and reconstruct the photo.

        `item` may contain only {"path": ...}, for example an item saved in an
        earlier session. Read everything you need from that file.
        """
        # TODO(student): only if you implement Feature A.
        raise NotImplementedError("decode_image")

    def match_style(self, prompt: str, k: int = 5) -> dict:
        """Feature B, Semantic Curator. Rank gallery paintings for a text prompt.

        This runs before any content photo is chosen. Do not run style
        transfer here; the UI calls generate() with the painting the user picks.
        Raise ValueError when the prompt is empty.

        Return:
          ranked: list of {"file", "title", "artist", "score"}, best first,
                  at most k items; "file" must be a key of self.style_by_file
          method: str, for example "CLIP ViT-B-32 cosine similarity"
          prompt: str, the prompt you used
        """
        # TODO(student): only if you implement Feature B.
        raise NotImplementedError("match_style")

    def match_vibe(self, journal: str) -> dict:
        """Feature C, Vibe Matcher. Classify the sentiment of a journal note.

        Map the sentiment to a hard-coded painting. The UI then calls
        generate() with that painting. Raise ValueError when the note is empty.

        Return:
          sentiment: str, score: float in [0, 1]
          style_file: str, a key of self.style_by_file
          rule: str, one sentence explaining the mapping
        """
        # TODO(student): only if you implement Feature C.
        raise NotImplementedError("match_vibe")

    def advise_styles(self, image: Image.Image, k: int = 5) -> dict:
        """Feature D, Style Advisor. Rank paintings for a photo.

        Do not call stylize or generate here; recommendation is evaluated
        without style transfer. The user picks a painting in the UI and
        can send it to the Generate tab.

        Return:
          ranked: list of {"file", "title", "artist", "score"}, best first,
                  length k; "file" must be a key of self.style_by_file
                  (add "reason": str per item if your method has one)
          method: str
          subject: optional, the analyze_subject dict if your ranking uses it
        """
        # TODO(student): only if you implement Feature D.
        raise NotImplementedError("advise_styles")

    def custom_feature(self, image: Image.Image, note: str, **kwargs) -> dict:
        """Feature E, your approved proposal.

        Return a dict the Feature E panel can display. Include "summary": str.
        Include "image" only if your feature produces one.
        """
        # TODO(student): only if you implement Feature E and it was approved.
        raise NotImplementedError("custom_feature")
