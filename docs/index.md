---
html_theme.sidebar_secondary.remove: true
description: ACORN trains neural encoders against worst-case input perturbations, so a decoder trained on earlier recording days keeps working on new days, with no recalibration.
---

# ACORN

```{raw} html
<div class="acorn-landing">

<header class="al-hero">
  <div class="al-wrap al-hero__inner">
    <picture class="al-hero__wordmark al-reveal">
      <source srcset="_static/brand/acorn-wordmark-hero.webp" type="image/webp">
      <img src="_static/brand/acorn-wordmark-hero.png" alt="ACORN" width="480" height="131" decoding="async" fetchpriority="high">
    </picture>
    <p class="al-tagline al-reveal">Robust neural embeddings enable recalibration-free neural decoders</p>
    <p class="al-lede al-reveal">ACORN trains neural encoders against worst-case input perturbations, so a decoder trained on earlier recording days keeps working on new days &mdash; with no recalibration and not a single trial from the new session.</p>
    <div class="al-buttons al-reveal">
      <a class="al-btn al-btn--primary" href="start/index.html">Get started</a>
      <a class="al-btn al-btn--outline" href="demos/index.html">Try a demo</a>
      <span class="al-btn al-btn--muted" aria-disabled="true">Paper &middot; preprint coming soon</span>
      <a class="al-btn al-btn--ghost" href="https://github.com/AdaptiveMotorControlLab/acorn"><i class="fa-brands fa-github" aria-hidden="true"></i> GitHub</a>
    </div>
  </div>
</header>

<section class="al-section" aria-labelledby="al-overview">
  <div class="al-wrap">
    <h2 id="al-overview" class="al-h2 al-reveal">ACORN at a glance</h2>
    <figure class="al-figure al-reveal">
      <div class="al-figure__frame">
        <img src="_static/figures/fig1_overview.png" alt="Overview of ACORN on handwriting decoding. Neural activity is decoded into characters; a reference sample is perturbed by PGD inside an l2 ball; the encoder is trained on clean and perturbed samples; at test time the frozen model decodes unseen days zero-shot, and a language model refines the output." width="2144" height="668">
      </div>
      <figcaption>Figure 1 of the paper. Train on earlier days, decode later days with frozen parameters, then refine with a language model. <a href="concepts/why-acorn.html">Read the idea in plain language</a>.</figcaption>
    </figure>
  </div>
</section>

<section class="al-section al-section--tint" aria-labelledby="al-motion">
  <div class="al-wrap">
    <h2 id="al-motion" class="al-h2 al-reveal">ACORN-Multi in motion</h2>
    <p class="al-sub al-reveal">One shared encoder serves every dataset, and each dataset keeps its own decoder. <a href="concepts/how-acorn-trains.html#single-dataset-acorn-and-acorn-multi">How ACORN-Multi trains</a>.</p>
    <figure class="al-figure al-reveal">
      <video class="acorn-video" muted loop playsinline preload="none" poster="_static/media/acorn-multi-motor-poster.webp" width="1280" height="694" aria-label="Animation of ACORN-Multi on two motor datasets. Each spike raster enters through its own input layer, one shared encoder maps both into a three-dimensional embedding, and a decoder per dataset predicts the cursor path, drawn dashed against the true solid path.">
        <source src="_static/media/acorn-multi-motor.mp4" type="video/mp4">
      </video>
      <figcaption>ACORN-Multi on two motor datasets. Each dataset's spike raster enters through its own input layer, one shared encoder <i>f</i> embeds both, and a decoder per dataset (<i>g</i><sub>1</sub>, <i>g</i><sub>2</sub>) predicts the cursor path. Solid: true path. Dashed: predicted path.<span class="acorn-video-open"><a href="_static/media/acorn-multi-motor.mp4">Open full size</a></span></figcaption>
    </figure>
    <figure class="al-figure al-reveal">
      <video class="acorn-video" muted loop playsinline preload="none" poster="_static/media/acorn-multi-language-poster.webp" width="1920" height="504" aria-label="Animation of ACORN-Multi on an attempted-handwriting dataset and an attempted-speech dataset. One shared encoder embeds both; one decoder emits characters and the other emits phonemes; a language model turns each stream into a sentence, shown with its word error rate.">
        <source src="_static/media/acorn-multi-language.mp4" type="video/mp4">
      </video>
      <figcaption>ACORN-Multi on an attempted-handwriting dataset and an attempted-speech dataset. One shared encoder <i>f</i> embeds both; decoder <i>g</i><sub>1</sub> emits characters and <i>g</i><sub>2</sub> emits phonemes; a language model (LM<sub>1</sub>, LM<sub>2</sub>) turns each stream into a sentence, shown with its word error rate (WER).<span class="acorn-video-open"><a href="_static/media/acorn-multi-language.mp4">Open full size</a></span></figcaption>
    </figure>
  </div>
</section>

<section class="al-section" aria-labelledby="al-why">
  <div class="al-wrap">
    <h2 id="al-why" class="al-h2 al-reveal">Why it matters</h2>
    <div class="al-steps">
      <article class="al-card al-step al-reveal">
        <span class="al-step__n" aria-hidden="true">1</span>
        <h3>The problem</h3>
        <p>Neural recordings drift from day to day, so a brain-computer interface decoder trained yesterday gets worse today. The usual fix is recalibration with fresh, labelled data from the new session, which is a heavy burden on the people who rely on the device.</p>
      </article>
      <article class="al-card al-step al-reveal">
        <span class="al-step__n" aria-hidden="true">2</span>
        <h3>The idea</h3>
        <p>Learn a contrastive embedding of the neural activity, and train it against worst-case perturbations: a projected-gradient (PGD) attack inside an &#8467;<sub>2</sub> ball. Features that survive the attack tend to survive drift.</p>
      </article>
      <article class="al-card al-step al-reveal">
        <span class="al-step__n" aria-hidden="true">3</span>
        <h3>The result</h3>
        <p>Decode unseen days zero-shot: the encoder and decoder stay frozen, and the new session contributes no data, no labels and no parameter updates.</p>
      </article>
    </div>
  </div>
</section>

<section class="al-section al-section--tint" aria-labelledby="al-results">
  <div class="al-wrap">
    <h2 id="al-results" class="al-h2 al-reveal">Key results</h2>
    <p class="al-sub al-reveal">Offline results from the paper. Each card names the two models it compares. <a href="concepts/why-acorn.html#what-the-paper-reports">How the numbers are computed</a>.</p>
    <div class="al-stats">
      <article class="al-card al-stat al-reveal">
        <p class="al-stat__kicker">Language error &middot; all test days</p>
        <p class="al-stat__big">0.239 <span>vs 0.428</span></p>
        <div class="al-bars" role="img" aria-label="ACORN-Multi 0.239, CORP 0.428">
          <div class="al-bar al-bar--acorn" style="--w:55.8%"><b>ACORN-Multi</b><i>0.239</i></div>
          <div class="al-bar al-bar--corp" style="--w:100%"><b>CORP</b><i>0.428</i></div>
        </div>
        <p class="al-stat__note">44.2% lower than CORP. Lower is better. Macro-average over twelve dataset and metric combinations, five seeds. Pools the seen-day and unseen-day test sets.</p>
      </article>
      <article class="al-card al-stat al-reveal">
        <p class="al-stat__kicker">Language error &middot; unseen days only</p>
        <p class="al-stat__big">0.330 <span>vs 0.550</span></p>
        <div class="al-bars" role="img" aria-label="ACORN-Multi 0.330, CORP 0.550">
          <div class="al-bar al-bar--acorn" style="--w:60%"><b>ACORN-Multi</b><i>0.330</i></div>
          <div class="al-bar al-bar--corp" style="--w:100%"><b>CORP</b><i>0.550</i></div>
        </div>
        <p class="al-stat__note">Single-dataset ACORN: 0.350. GRU-ADV: 0.516. The number to watch, because the model never saw these days.</p>
      </article>
      <article class="al-card al-stat al-reveal">
        <p class="al-stat__kicker">Motor decoding R&sup2; &middot; all evaluated sessions</p>
        <p class="al-stat__big">0.572 <span>vs 0.256</span></p>
        <div class="al-bars" role="img" aria-label="ACORN-Multi 0.572, CycleGAN 0.256">
          <div class="al-bar al-bar--acorn" style="--w:100%"><b>ACORN-Multi</b><i>0.572</i></div>
          <div class="al-bar al-bar--cyclegan" style="--w:44.8%"><b>CycleGAN</b><i>0.256</i></div>
        </div>
        <p class="al-stat__note">Higher is better. Mean over all sessions of the four macaque datasets, most of them unseen days. Single-dataset ACORN: 0.527. CycleGAN realigns on the neural data of each new day; ACORN gets none.</p>
      </article>
      <article class="al-card al-stat al-stat--zero al-reveal">
        <p class="al-stat__kicker">Zero-shot &middot; unseen days</p>
        <p class="al-stat__big al-stat__big--word">No recalibration</p>
        <div class="al-zs" role="img" aria-label="Earlier days train the model. The encoder and decoder are then frozen, and new days are decoded with no update.">
          <div class="al-zs__col">
            <span class="al-zs__label">Earlier days</span>
            <span class="al-zs__days al-zs__days--train" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
          </div>
          <div class="al-zs__mid" aria-hidden="true">
            <svg class="al-zs__lock" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" focusable="false"><rect x="5" y="11" width="14" height="10" rx="2.5"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>
            <span class="al-zs__arrow"></span>
            <small>frozen</small>
          </div>
          <div class="al-zs__col">
            <span class="al-zs__label">New days</span>
            <span class="al-zs__days al-zs__days--new" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span>
          </div>
        </div>
        <p class="al-stat__note">ACORN receives no neural activity, no labels and no parameter updates from an unseen day before decoding it.</p>
      </article>
    </div>
  </div>
</section>

<section class="al-section" aria-labelledby="al-data">
  <div class="al-wrap">
    <h2 id="al-data" class="al-h2 al-reveal">Datasets in the paper</h2>
    <div class="al-datasets">
      <article class="al-card al-ds al-reveal">
        <h3>Language</h3>
        <p class="al-chips"><span>NLP10</span><span>NLP21</span></p>
        <p>Attempted handwriting.</p>
        <p class="al-chips"><span>Speech24</span><span>Speech45</span></p>
        <p>Attempted speech.</p>
      </article>
      <article class="al-card al-ds al-reveal">
        <h3>Motor</h3>
        <p class="al-chips"><span>CO-M</span><span>RT-M</span><span>IW-J</span><span>PG-P</span></p>
        <p>Four macaque datasets: reaching, wrist and grasp.</p>
      </article>
      <article class="al-card al-ds al-reveal">
        <h3>Robustness</h3>
        <p class="al-chips"><span>Perich</span></p>
        <p>111 sessions, used to stress-test encoders under noise and attack.</p>
      </article>
    </div>
    <p class="al-more al-reveal"><a href="guides/data-sources.html">Where the data comes from &rarr;</a></p>
  </div>
</section>
```

```{raw} html
<section class="al-section al-section--tint" aria-labelledby="al-code">
  <div class="al-wrap">
    <h2 id="al-code" class="al-h2 al-reveal">Train in a few lines</h2>
    <p class="al-sub al-reveal">Install with <code>pip install "acorn @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"</code>, then train. Each call is a full run, so use a GPU; the <a href="demos/index.html">demos</a> use lighter settings.</p>
  </div>
</section>
```

:::::::{div} al-band al-band-tint
::::::{div} al-wrap al-code al-reveal
:::::{tab-set}

::::{tab-item} Motor
```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["co_m"],            # macaque dataset CO-M
    embedding_dim=64,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),
)
result = acorn.train_model(cfg)
print(result.metrics["per_dataset"]["co_m"]["r2_seen_test"])
```
::::

::::{tab-item} Language
```python
import acorn

cfg = acorn.SequenceTrainConfig(
    dataset_keys=["nlp21"],           # handwriting dataset NLP21
    adv=acorn.AdvConfig(enabled=True, eps=0.8, style="channel"),
)
result = acorn.train_model(cfg)

# or skip training and load a pretrained pack
result = acorn.load_pretrained("nlp21-acorn")
```
::::

:::::
::::::
:::::::

```{raw} html
<section class="al-section" aria-labelledby="al-demos">
  <div class="al-wrap">
    <h2 id="al-demos" class="al-h2 al-reveal">Demo notebooks</h2>
    <p class="al-sub al-reveal">Notebooks that train ACORN on real recordings, saved with their outputs so you can read them before you run them. Most use lighter settings than the paper and run on a free Colab GPU; the four-language-dataset demo trains at the paper's step count and needs a data-centre GPU for many hours.</p>
    <div class="al-gallery">
      <a class="al-card al-demo al-reveal" href="demos/notebooks/demo_macaque_multi.html">
        <img src="_static/thumbs/demo_macaque_multi.png" alt="" loading="lazy">
        <span class="al-demo__body"><b>ACORN-Multi on four macaque datasets</b><i>Motor &middot; CO-M, RT-M, IW-J, PG-P</i></span>
      </a>
      <a class="al-card al-demo al-reveal" href="demos/notebooks/demo_perich_multi.html">
        <img src="_static/thumbs/demo_perich_multi.png" alt="" loading="lazy">
        <span class="al-demo__body"><b>Perich reaching, ACORN-Multi</b><i>Motor &middot; Perich</i></span>
      </a>
      <a class="al-card al-demo al-reveal" href="demos/notebooks/demo_nlp21.html">
        <img src="_static/thumbs/demo_nlp21.png" alt="" loading="lazy">
        <span class="al-demo__body"><b>Handwriting decoding on NLP21</b><i>Language &middot; NLP21</i></span>
      </a>
      <a class="al-card al-demo al-reveal" href="demos/notebooks/demo_language_multi.html">
        <img src="_static/thumbs/demo_language_multi.png" alt="" loading="lazy">
        <span class="al-demo__body"><b>ACORN-Multi on four language datasets</b><i>Language &middot; NLP10, NLP21, Speech24, Speech45</i></span>
      </a>
    </div>
    <p class="al-more al-reveal"><a href="demos/index.html">Browse all demos &rarr;</a> &nbsp;&middot;&nbsp; <a href="reproduce.html">Reproduce the paper &rarr;</a></p>
  </div>
</section>

<section class="al-section al-section--tint" aria-labelledby="al-cite">
  <div class="al-wrap al-cite">
    <h2 id="al-cite" class="al-h2 al-reveal">Cite ACORN</h2>
  </div>
</section>
```

::::{div} al-band al-band-tint
:::{div} al-wrap al-code al-cite-code al-reveal
```bibtex
@article{acorn2026,
  title  = {Robust neural embeddings enable recalibration-free neural decoders},
  year   = {2026},
  note   = {Preprint. Authors and link will be added when it is posted.}
}
```
:::
::::

```{raw} html
<footer class="al-footer">
  <div class="al-wrap al-footer__inner">
    <div class="al-footer__brand"><img src="_static/brand/acorn-mark-64.png" alt="" width="28" height="28"> <b>ACORN</b> <span>&copy; 2026 ACORN contributors</span></div>
    <nav class="al-footer__links" aria-label="Footer">
      <a href="start/index.html">Docs</a>
      <a href="demos/index.html">Demos</a>
      <a href="https://github.com/AdaptiveMotorControlLab/acorn">GitHub</a>
      <a href="project/changelog.html">Changelog</a>
      <a href="project/license.html">License</a>
    </nav>
  </div>
</footer>

</div>
```

```{toctree}
:hidden:
:maxdepth: 2

start/index
concepts/index
demos/index
guides/index
reproduce
api/index
project/index
```
