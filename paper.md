# Detecting Voice Cloning Attacks via Timbre Watermarking

**Published at:** Network and Distributed System Security (NDSS) Symposium 2024  
**Date:** 26 February - 1 March 2024  
**Location:** San Diego, CA, USA  
**ISBN:** 1-891562-93-2  
**DOI:** https://dx.doi.org/10.14722/ndss.2024.24200  
**ArXiv:** arXiv:2312.03410v1 [cs.SD] 6 Dec 2023

---

## Abstract

Nowadays, it is common to release audio content to the public, for social sharing or commercial purposes. However, with the rise of voice cloning technology, attackers have the potential to easily impersonate a specific person by utilizing his publicly released audio without any permission. Therefore, it becomes significant to detect any potential misuse of the released audio content and protect its timbre from being impersonated.

To this end, we introduce a novel concept, **"Timbre Watermarking"**, which embeds watermark information into the target individual's speech, eventually defeating the voice cloning attacks. However, there are two challenges:

1. **Robustness**: The attacker can remove the watermark with common speech preprocessing before launching voice cloning attacks
2. **Generalization**: There are a variety of voice cloning approaches for the attacker to choose, making it hard to build a general defense against all of them

To address these challenges, we design an end-to-end voice cloning-resistant detection framework. The core idea of our solution is to embed the watermark into the frequency domain, which is inherently robust against common data processing methods. A repeated embedding strategy is adopted to further enhance the robustness. To acquire generalization across different voice cloning attacks, we modulate their shared process and integrate it into our framework as a distortion layer.

Experiments demonstrate that the proposed timbre watermarking can:

- Defend against different voice cloning attacks
- Exhibit strong resistance against various adaptive attacks (e.g., reconstruction-based removal attacks, watermark overwriting attacks)
- Achieve practicality in real-world services such as PaddleSpeech, Voice-Cloning-App, and so-vits-svc

Audio samples are available at: https://timbrewatermarking.github.io/samples

---

## I. INTRODUCTION

> _"The voice is an instrument that you can learn to play and use in a way that is uniquely yours."_  
> – Kristin Linklater

We are already in the era of the **Ear Economy**, where audio content has become increasingly popular in today's digital landscape. Many individuals enjoy sharing their voice artworks (e.g., music recordings, audio books, soundtracks) on public platforms, such as Spotify, Audible, Himalaya, SoundCloud, etc. Those services have significantly changed the way people consume content for entertainment and gaining knowledge.

### The Problem

Unfortunately, the rise of voice cloning technology exposes new security challenges to the audio content sharing services. Recent advances in voice cloning leverage deep learning to accurately synthesize human voices indistinguishable from the target ones. This technology has been widely applied in different scenarios:

- **Entertainment industry**: Creating synthetic voices for characters in movies and video games
- **Healthcare**: Generating voices for patients who have lost their ability to speak due to illness or injury

However, an adversary can also exploit this technology to generate voices of other persons' timbre (i.e., patterns, intonations, and other characteristics of human speech) for illegal or unauthorized purposes. This is dubbed **voice cloning attack**, which can cause various severe consequences:

- Financial losses
- Reputation damage
- Copyright infringement

**Example**: A clip on YouTube shows that Biden announced a plan of launching a nuclear attack against Russia, which was created by voice cloning and could cause public panic.

### Our Solution

Therefore, unauthorized synthesis of valuable timbre shall not be acceptable, and it is crucial to establish safeguards against the potential misuse of voice cloning technology. To address the limitations of existing solutions, motivated by recent deep model watermarking technology, we introduce a novel concept called **"Timbre Watermarking"** to protect the released timbre against voice cloning.

![Process Overview](https://timbrewatermarking.github.io/samples)  
_Figure 1: The process of embedding and extracting "Timbre Watermarking" for detecting voice cloning attacks._

**How it works:**

1. We proactively embed watermark information (e.g., ownership) into the target voice before releasing it to the public
2. The watermarked voice is indistinguishable from the original one - users will not notice its existence
3. An attacker may collect such watermarked voice without permission and apply voice cloning
4. By extracting the watermark information from the synthetic voice, we detect the fake speech and track its original timber reliably

### Key Challenges

Current audio watermarking methods have demonstrated success in preserving fidelity while guaranteeing normal robustness. However, they cannot be applied for timbre watermarking due to their incapability of handling voice cloning attacks. We identify two main challenges:

1. **Generalization**: We do not know how the attacker would launch voice cloning attacks (data collection, generative model, cloning strategies, etc.). It is difficult to embed a timbre watermark that can resist all types of possible voice cloning strategies.

2. **Robustness**: The attacker may attempt to remove potential watermarks by preprocessing the voice:
   - Cropping the voice to randomize speech length and complicate resynchronization
   - Compressing audio signals to damage the hidden watermark
   - The indeterminate length and scale of synthesized speech will fail traditional resynchronization processes

### Our Approach

We propose a novel end-to-end timbre watermarking framework to defeat voice cloning attacks:

**1. Enhanced Robustness:**

- Embed watermark information into the transform domain
- Adopt Short-Time Fourier Transform (STFT) to transfer audio wave
- Embed watermark into frequency domain (vertical direction), inherently robust against voice processing along time domain (horizontal direction)
- Repeat embedding strategy along horizontal direction
- During extraction: average the extracted watermark along horizontal direction

**2. Enhanced Generalization:**

- Investigate existing popular voice cloning strategies
- Find common processing operations: scale modification, normalization, phase information discarding, waveform reconstruction
- Insert these processes as a distortion layer between watermark embedding and extraction modules
- Train them together in an end-to-end way
- After training: discard distortion layer and use other modules for embedding and extraction

### Contributions

The primary contributions of our work are:

1. **Novel Concept**: We point out that timbre rights are at significant risk of being compromised by voice cloning attacks and introduce "Timbre Watermarking" as a viable defense.

2. **End-to-End Framework**: We propose an end-to-end voice cloning-resistant audio watermarking framework that:

   - Repeatedly embeds watermark information in the frequency domain to resist common audio processing
   - Modulates the shared process of different voice cloning attacks as a distortion layer to obtain generalization

3. **Comprehensive Evaluation**: Extensive experiments demonstrate the generalization and robustness of our method against:
   - Different voice cloning attacks including adaptive ones
   - Real-world services: PaddleSpeech, Voice-Cloning-App, and so-vits-svc

---

## II. BACKGROUND AND RELATED WORKS

### A. Voice Cloning

Voice cloning refers to the process of creating a synthetic voice that closely resembles the voice/timbre of a target person. This is mainly achieved by two mainstream techniques:

1. **Voice Conversion**: Modifies the speech signal of an arbitrary speaker to make it sound like the target speaker's voice while preserving the linguistic content
2. **Text-to-Speech (TTS) Generation**: A more flexible method to generate desired speech of any given text without the need of original speech for transfer

This paper mainly focuses on TTS-based voice cloning attacks, though our method is also applicable to voice conversion techniques.

![TTS Pipeline](Fig 2)  
_Figure 2: The pipeline of the common TTS system._

#### TTS System Components

**1. Text Processing**

To generate high-quality speech output, text needs to be preprocessed to extract linguistic and acoustic features:

- **Text Normalization**: Converts text into standard form processable by TTS

  - Removing punctuation and special characters
  - Converting numbers to spoken form
  - Expanding abbreviations and acronyms

- **Linguistic Analysis**:
  - Segments text into units (sentences, phrases, words)
  - Converts to sequence of phonemes (basic units of sound)
  - Tokenizes phonemes using model-specific tokenizer
  - Prosody prediction: rhythm, stress, and intonation

**2. Acoustic Model**

Responsible for converting linguistic information into acoustic features (e.g., spectrograms), which determine the sound of synthesized speech.

**Evolution of Acoustic Models:**

- **Traditional models**: Simple statistical models
- **DNN-based models**: Superior performance
  - **Tacotron**: First DNN-based acoustic model using RNN
  - **Tacotron 2**: Enhanced with position-sensitive attention module
  - **FastSpeech**: Fully-convolutional sequence-to-sequence architecture
  - **FastSpeech 2**: Unsupervised training with acoustic prior

This paper adopts **Tacotron 2** and **FastSpeech 2** as default acoustic models.

**3. Vocoder**

Synthesizes speech signals based on analysis of constituent frequency bands and pitch information.

**Vocoder Types:**

- **Griffin-Lim**: Well-known vocoder that reconstructs original signal from STFT

  - Computationally inexpensive
  - Effective at reconstructing speech
  - Can introduce perceptible background noise and distortions
  - Sensitive to parameter choice

- **WaveGAN**: Deep learning algorithm using convolutional and deconvolutional layers

  - Generates realistic audio signals
  - May produce distorted/unstable output for complex or long signals

- **HiFiGAN**: Advanced training process with feature-matching loss functions

  - Multi-scale discriminative model
  - Generates high-fidelity audio signals
  - More natural and accurate than earlier GAN-based methods

- **VITS**: Widely-used end-to-end model that directly transfers text input to speech output

This paper adopts **Griffin-Lim** and **HiFiGAN** as default vocoders.

### B. Countermeasures against Voice Cloning Attacks

Existing strategies can be classified into two categories:

#### 1. Passive Detection-based Strategy

Seeks to identify whether suspect speech is from authentic humans or artificially generated through analysis of specific features.

**Methods:**

- **Audio-based CAPTCHA**: Uses metrics like short-term energy, average amplitude, zero-crossing rate
- **DeepSonar**: Leverages layer-wise neuron activation patterns
- **Void**: Efficient solution based on liveness detection, analyzes spectral power differences
- **Deep learning approaches**: Feature-based methods
- **One-Class**: One-class learning anti-spoofing system for unseen synthetic voice spoofing

**Limitations:**

- Cannot generalize to unseen data distributions
- Limited generalizability and credibility
- Can only detect synthetic speech, not trace original timbre

#### 2. Proactive Prevention-based Strategy

Focuses on disrupting the voice cloning process rather than detecting synthesized speech post facto.

**Example:**

- Adding adversarial perturbations to corrupt speech samples
  - **Issues**:
    - Degrades quality of target speech
    - Only applicable for voice conversion at inference stage
    - Cannot handle complex training process of TTS tasks

### C. Audio Watermarking

Audio watermarking technologies strive to achieve dual performance criteria: **fidelity** and **robustness**.

#### For Fidelity:

- Utilize frequency domain analysis to extract salient features
- Embed watermark by altering frequency domain features
- Modification of higher frequency components leads to enhanced fidelity
- Subtle adjustments to less prominent audio features contribute to imperceptibility
- Psychoacoustic modeling to set thresholds for watermark modifications

#### For Robustness:

- Resilience against common signal processing distortions
- Recent focus on complex conditions: re-recording, desynchronization, cropping

**Existing countermeasures against desynchronization:**

a) Leveraging synchronization codes or shift mechanisms with sliding windows for resynchronization
b) Employing time scaling invariant features to withstand scale transformations

**Examples:**

- **FSVC**: Audio feature insensitive to time-domain scale transformation
- **RFDLM**: Robust feature against scaling with synchronization codes

#### Limitations of Traditional Audio Watermarking:

- None exhibit satisfactory robustness against both cropping AND time scaling
- Cannot handle complex voice cloning process
- Deep learning-based end-to-end methods have limitations
- Fixed audio length makes it challenging to counteract desynchronization distortions

#### Our Solution's Advantages:

- Integrates time-independent features into audio watermarking
- Maintains watermark integrity even with cropping and time scaling
- Pursues novel robustness property against voice cloning attacks
- Simulates attacks and inserts between training of embedding and extraction
- Introduces extra discriminator for enhanced fidelity through adversarial training

---

## III. THREAT MODEL

The scenario involves three parties:

1. **Users**: Share their audio data on a public platform
2. **Platform Provider**: Seeks to protect shared audio from potential misuse
3. **Attacker**: Collects target audio from platform and attempts to generate synthetic audio with same timbre

### A. Users' Ability and Goal

- Register service with authorship information to access platform
- Hope their audio data will not be used maliciously
- Have the right to request platform protection over uploaded audio
- Can perform synthetic audio verification when suspiciously cloned audio is identified

### B. Platform Provider's Ability and Goal

**Watermark Embedding:**

- Applies watermark embedding algorithm $\text{EM}(\cdot)$ to embed watermark $w$ (e.g., authorship information) into users' speech samples $s$ before releasing them: $s' = \text{EM}(s, w)$
- Must guarantee speech fidelity: make $s_w$ similar to pristine $s$ as much as possible
- Let $S_w = \{s_1^w, s_2^w, \ldots, s_n^w\}$ represent a set of watermarked speech samples from target speaker $T$ with watermark $w$

**Watermark Extraction:**

- Has watermark extraction algorithm $\text{EX}(\cdot)$ to extract pre-defined watermark $w$ from $s_w$: $w' = \text{EX}(s_w) \rightarrow w$
- Given suspicious audio $s^*$, can apply $\text{EX}(\cdot)$ to check if any watermark can be extracted as evidence of voice cloning attacks

### C. Attacker's Ability and Goal

**Data Collection:**

- Let $S = \{s_1, s_2, \ldots, s_n\}$ be a set of speech samples from target speaker $T$
- Attacker collects $S$ and pre-processes it to construct text-speech dataset $D = \{(x_1, y_1), (x_2, y_2), \ldots, (x_m, y_m)\}$
  - $x_i$ is text transcription
  - $y_i$ is corresponding speech sample

**Model Training:**

- Trains TTS model $M$ in supervised way with $D$
- TTS model $M$ consists of Acoustic model $M_A$ and Vocoder $M_V$
- For arbitrary text transcription $\hat{x}$, $M$ can synthesize corresponding speech $\hat{y}$:

$$\hat{y} = M(\hat{x}) = M_V(M_A(\hat{x}))$$

**With Timbre Watermark:**

- Attacker can only obtain watermarked dataset from platform: $D_w = \{(x_1, y_1^w), (x_2, y_2^w), \ldots, (x_m, y_m^w)\}$
- Uses $D_w$ to train acoustic model $M_A^w$

#### Three Attack Scenarios:

**1. Professional Voice Cloning Attack**

Attacker is an expert on TTS tasks with capability of fine-tuning general vocoder $M_V$ on $D_w$ to acquire superior vocoder $M_V^w$:

$$\hat{y}_P^w = M_P^w(\hat{x}) = M_V^w(M_A^w(\hat{x}))$$

**2. Regular Voice Cloning Attack**

Attacker only trains acoustic model $M_A^w$ and appends off-the-shelf pre-trained vocoder $M_V$:

$$\hat{y}_R^w = M_R^w(\hat{x}) = M_V(M_A^w(\hat{x}))$$

**3. Low-quality Voice Cloning Attack**

Attacker lacks resources for high-quality pre-trained vocoders or capability of fine-tuning. Resorts to traditional non-deep learning techniques (e.g., Griffin-Lim algorithm):

$$\hat{y}_L^w = M_L^w(x) = \text{GL}(M_A^w(x))$$

### D. Adaptive Attacks

Attacker has knowledge of timbre watermarking strategy and tries to remove watermarks while preserving quality of cloned audio.

#### 1. Attackers without access to the watermarking model:

- Pre-process collected audio with harmful operations (severe compression, low pass filter)
- Launch watermark evading attack with VAE reconstruction
- Collect pristine data of target speaker and synthesize audio with mixed dataset

#### 2. Attackers with access to the watermarking model:

- Operate watermark overwriting attack (embed another watermark on collected watermarked data)
- Execute watermark evading attack by deploying watermark erasing VAE before voice cloning
- Explore location of embedded watermark and directly remove region before voice cloning
- Deploy classifier to detect watermark presence, use against synthesis model during training (domain-adversarial training)

#### 3. Combining multiple attack strategies:

Integrate diverse attack schemes: regular preprocessing, harmful preprocessing, domain-specific advanced training, VAE reconstruction, and watermark overwriting.

---

## IV. METHODOLOGY

![Framework Overview](Fig 4)  
_Figure 4: Overview of our proposed timbre watermark framework._

The framework consists of three components:

1. **Watermark Embedding Module**
2. **Watermark Extraction Module**
3. **Distortion Layer** (to bolster robustness against distortions)

These components are jointly trained.

### A. Watermark Embedding

Similar to many audio-based information hiding methods, we adopt the widely-used **linear spectrogram** of speech audios as the carrier to embed watermark information. This step allows us to add the same watermark in the frequency domain at different time periods for time-independence, due to the short time window property brought about by the time-frequency localization of STFT.

#### Process:

**1. STFT Transformation**

Given single-channel raw speech audio $a$ of flexible length $N$, we apply Short-Time Fourier Transform:

$$s, p = \text{STFT}(a)$$

where $s$ is the magnitude spectrogram (carrier) and $p$ is the phase information.

**2. Encode Carrier**

Feed $s$ into Carrier Encoder $\text{EN}_c$ to obtain encoded carrier features:

$$f_c = \text{EN}_c(s)$$

**3. Encode Watermark**

Feed $n$-bit watermark information $w$ into Watermark Encoder $\text{EN}_w$:

$$f_w = \text{EN}_w(w)$$

**4. Concatenate Features**

Considering flexible speech length, we **repeat** $f_w$ along the time axis to achieve time-independence: $\text{Repeat}(f_w, t)$, whose shape size is consistent with $f_c$.

We also introduce skip concatenation to increase nonlinearity and preserve original carrier information:

$$f^+ = \text{Concatenate}(f_c, s, \text{Repeat}(f_w, T))$$

where $f_w \in \mathbb{R}^{C_w \times 1 \times H}$, $f_c \in \mathbb{R}^{C_v \times T \times H}$, and $f^+ \in \mathbb{R}^{(C_w+1+C_v) \times T \times H}$.

**5. Embed Watermark**

Feed $f^+$ into Watermark Embedder $\text{EM}$ to obtain watermarked spectrogram:

$$s_w = \text{EM}(f^+)$$

**6. Reconstruct Audio**

Apply Inverse STFT to decoded spectrogram $s_w$ and original phase information $p$:

$$a_w = \text{ISTFT}(s_w, p)$$

#### Loss Functions:

**Embedding Loss** (ensure audio quality fidelity):

$$L_e = \frac{1}{M} \sum_{i=1}^{M} ((a_w)_i - a_i)^2$$

where $M$ is the length of audio in time dimension.

**Adversarial Loss** (improve fidelity and minimize domain gap):

$$L_{adv} = -\log(\sigma(D(a_w)))$$

where discriminator $D$ is constrained by:

$$L_d = -\log(\sigma(D(a))) - \log(1 - \sigma(D(a_w)))$$

and $\sigma(\cdot)$ denotes the sigmoid function.

### B. Watermark Extracting

Given watermarked speech $a_w$, the decoder needs to recover watermark $w'$ consistent with original watermark $w$.

#### Process:

**1. STFT Transformation**

Apply STFT on $a_w$ to obtain phase information $p_w$ and spectrogram $s_w$

**2. Extract Watermark Features**

Feed into Watermark Extractor:

$$f'_w = \text{EX}(s_w)$$

**3. Decode Watermark**

Use Watermark Decoder to decode from time domain (horizontal direction) averaged watermark features:

$$w' = \text{DE}(\text{Average}(f'_w))$$

This average operation corresponds to the previous repeat operation, realizing time-independence of watermarking.

**Extraction Loss** (ensure accuracy of watermark extraction):

$$L_w = \frac{1}{N} \sum_{i=1}^{N} (w'_i - w_i)^2$$

where $N$ is the length of watermark sequence.

### C. Distortion Layer

To enhance robustness against voice cloning attacks, we insert a distortion layer between watermark embedding and extraction stages.

Given watermarked audio signal $a_w$, we obtain distorted audio after distortion layer:

$$\hat{a}_w = \text{DP}(a_w)$$

which is then fed into the watermark extracting stage.

**Note:** The distortion layer is only appended in training stage and will be discarded in actual embedding and extraction stages.

#### Components:

**1. ISTFT Distortion**

When performing ISTFT, if amplitude spectrogram is modified to embed watermark while phase remains unchanged, final signal will be complex matrix. We only keep the real part as final signal, which incurs some loss. This differential distortion is included in embedding process.

**2. Normalization Distortion**

During speech synthesis training, timbre information is unrelated to overall energy/amplitude. Speech synthesis model often normalizes amplitude:

$$a_w^n = \frac{a_w}{\max(|a_w|)}$$

This normalization may result in potential erasure of watermark information.

**3. Transformation Distortion**

For speech synthesis, mel-spectrogram is mainly used as supervisory signal. Perform mel-transform operation:

$$\hat{ms}_w = \text{Mel}(a_w^n)$$

**4. Wave Reconstruction Distortion**

During synthesis, vocoder is employed to reconstruct waveform from mel-spectrogram while omitting phase information. This transformation is irreversible and lossy.

We employ conventional rule-based Griffin-Lim as vocoder:

$$\hat{a}_w = \text{GL}(\hat{ms}_w)$$

This introduces more severe distortions compared to learnable vocoders, enhancing transferable robustness.

#### Pipeline of Distortion Layer:

$$\text{DP}(a_w) = \text{GL}\left(\text{Mel}\left(\frac{a_w}{\max(|a_w|)}\right)\right)$$

**Watermark Recovery from Distorted Audio:**

Apply STFT on $\hat{a}_w$ to obtain $\hat{p}_w$ and $\hat{s}_w$:

$$\hat{f}'_w = \text{EX}(\hat{s}_w)$$

$$\hat{w}' = \text{DE}(\text{Average}(\hat{f}'_w))$$

**Distorted Extraction Loss:**

$$\hat{L}_w = \frac{1}{m} \sum_{i=1}^{m} (\hat{w}'_i - w_i)^2$$

### D. End-to-end Protection

#### Model Training

Jointly train the three modules. The whole loss function:

$$L = \lambda_e \cdot L_e + \lambda_{adv} \cdot L_{adv} + \lambda_w \cdot (L_w + \hat{L}_w)$$

where $\lambda_e$, $\lambda_d$, and $\lambda_w$ are hyper-parameters to balance the three terms.

Simultaneously optimize for watermark extraction accuracy from both distorted and undistorted watermarked audio, ensuring generalization. Train discriminator $D$ to minimize loss $L_d$.

#### Watermark Embedding

Before releasing original audio, platform provider embeds pre-defined watermark information (e.g., bit string) into it using well-trained $\text{EN}_c$, $\text{EN}_w$, and $\text{EM}$.

#### Watermark Extraction and Attack Detection

Given suspicious audio:

1. Adopt well-trained Extractor $\text{EX}$ and $\text{DE}$ to extract watermark
2. Use bit recovery accuracy to evaluate similarity between extracted and ground-truth watermark
3. If accuracy > pre-defined threshold: claim suspicious audio is synthesized from protected ones without permission, and voice cloning attack is detected

---

## V. EXPERIMENTS

### A. Experiment Setup

#### Implementation Details

**Network Architectures:**

- For $\text{EN}_c$, $\text{EM}$, and $\text{EX}$: Simple fully 2D convolutional networks

  - Maintain dimensions of feature maps at each layer
  - Employ skip gated block as fundamental unit
  - Integrates Gated CNN with skip connection

- **Watermark Encoder** $\text{EN}_w$: Fully connected layer with LeakyReLU activation
- **Watermark Decoder** $\text{DE}$: Pure linear layer
- **Discriminator** $D$: STFT + three ReluBlocks + average pooling + linear layer

**Training Configuration:**

- Optimizer: Adam with $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$
- Learning rate: $2 \times 10^{-5}$
- Loss weights: $\lambda_e = 1$, $\lambda_w = \lambda_d = 0.01$

**STFT Parameters:**

- Filter length: 1024
- Hop length: 256
- Window function length: 1024

#### Datasets

**Voice Cloning Model:**

- **LJSpeech**: Well-established benchmark dataset for speech synthesis
  - Clip length varies from 1 to 10 seconds
  - Includes well-aligned text-speech pairs

**Watermarking Model:**

- **Training**: LibriSpeech `train_clean100` (audio length ~10 seconds)
- **Testing**: LibriSpeech standard testing set with 2620 audio samples

All audio samples resampled to 22.05 kHz. No overlap between training data of watermarking model and voice cloning models.

#### Metrics

**Fidelity Evaluation (Quality of Watermarked Audio):**

_Objective Metrics:_

- **SNR (Signal-to-Noise Ratio)**: Measures magnitude of quality loss
- **PESQ (Perceptual Evaluation of Speech Quality)**: Better assessment of speech quality by considering human auditory system
- **SECS (Speaker Encoder Cosine Similarity)**: Evaluates fidelity using speaker similarity
  - Higher value indicates stronger similarity
  - Used for voice authentication
  - Audio determined to bypass authentication when SECS > 0.9

_Subjective Metric:_

- **MOS (Mean Opinion Score)**: 10 participants rate naturalness and quality
  - 1: Bad, 2: Poor, 3: Fair, 4: Good, 5: Excellent

**Watermark Extraction Effectiveness:**

- **ACC (Bit Recovery Accuracy)**: Calculated from all audios in LibriSpeech test set (each audio embedded with random watermark)
- **Robustness Against Voice Cloning**: ACC derived from 500 synthesized speech samples (identical watermark) corresponding to 500 text segments from LJSpeech test set

**Default watermark length**: 10 bits

### B. Fidelity

We compare fidelity of protected audio between our method and adversarial perturbation-based method (Huang et al.). Note: This comparison is only for fidelity evaluation, as their method is not effective against different voice cloning attacks.

#### Objective Fidelity Comparison

![Figure 5: Objective fidelity comparison](Fig 5)  
_Figure 5: Objective fidelity comparison with the baseline. Green triangles represent the mean values and red lines indicate the median values._

**Results:**

- Our method has superior fidelity to Huang's method for all metrics (SNR, PESQ, SECS)
- Particularly for SECS (speaker similarity), our method outperforms by a large margin

#### Subjective Fidelity Comparison

![Figure 6: MOS comparison](Fig 6)  
_Figure 6: Subjective fidelity comparison (MOS) with the baseline. Black dots are means and white dots are medians._

**Results:**

- Selected 20 distinct segments of watermarked, non-watermarked, and adversarial audio
- 10 participants rated speech quality
- Conclusion consistent with objective evaluation

Audio samples available on project website.

### C. Generalization

We demonstrate general effectiveness against different voice cloning attacks:

1. Professional voice cloning attack
2. Regular voice cloning attack
3. Low-quality voice cloning attack

All speech data of target speaker are watermarked. Two different 10-bit watermarks randomly generated for repeated testing, reporting average results.

#### Results Summary (Table I)

**Professional Voice Cloning Attack:**

- Attacker trains acoustic model and fine-tunes vocoder specifically for target speaker
- Acoustic models: Fastspeech2, Tacotron2
- Vocoder: Hifi-GAN\* (fine-tuned on watermarked data with 1K segments)
- End-to-end: VITS

**Result**: 100% watermark extraction accuracy across all professional attacks

**Regular Voice Cloning Attack:**

- Attacker uses pre-trained vocoder (Hifi-GAN) without fine-tuning
- Trains only acoustic model on watermarked data

**Result**: High ACC (over 99%)

**Low-quality Voice Cloning Attack:**

- Attacker uses Griffin-Lim vocoder (no trainable parameters)
- Trains acoustic model on watermarked data

**Result**: 100% watermark extraction accuracy

**Comparison with Watermark-free Data (Table II):**

- When all models trained on watermark-free data, extraction behaves like random guessing (~50% ACC)
- Highlights effectiveness of timbre watermarking solution
- Watermarking has negligible impact on synthesized speech quality

### D. Robustness

We evaluate robustness against unseen distortions including cropping and preprocessing operations.

#### Robustness Against Cropping

![Figure 7: Cropping robustness](Fig 7)  
_Figure 7: Robustness against different cropping strategies._

**Key Finding:** Even when 90% of audio is cropped, watermark can still be extracted with 100% accuracy

**Cropping Strategies Tested:**

- Cropping from front
- Cropping from middle
- Cropping from behind

**Note:** Unlike synchronization-preserving cropping in prior works, we directly crop audio to lose synchronization in time dimension. Results indicate our watermarking scheme can resist desynchronization attacks as it is intrinsically robust to distortions in time domain.

#### Robustness Against Common Preprocessing (Table III)

Watermarked audio can resist various preprocessing operations with above 90% ACC in all cases:

**Tested Operations:**

- **Resampling** (16 kHz, 8 kHz)
- **Amplitude Scaling** (20%, 40%, 60%, 80%)
- **MP3 Compression** (8-64 kbps)
- **Recount** (8 bps)
- **Median Filtering** (5-35 samples)
- **Low Pass Filtering** (2000 Hz)
- **High Pass Filtering** (500 Hz)
- **Gaussian Noise** (20-40 dB)

### E. Resistance Against Adaptive Attacks

#### 1. Preprocessing Before Voice Cloning Attack

**Regular Preprocessing** (no significant quality degradation):

- Resampling 16K
- MP3 compression 64kbps
- Combined

**Result (Table IV)**: 100% ACC for all, maintains SECS > 0.90

**Harmful Preprocessing** (severe impact on quality):

- MP3 compression 8kbps
- Low-pass filtering 2000 Hz
- Combined

**Result**: Still achieves nearly 90% ACC, though quality significantly degraded (SECS ~0.65)

#### 2. Voice Cloning with Partial Unwatermarked Data

Attacker has access to some unwatermarked speech data of target speaker.

![Figure 8: Performance with different watermark ratios](Fig 8)  
_Figure 8: The performance of our method against voice cloning attacks with different watermark ratios._

**Results:**

- 75% watermarked data → 96.38% extraction accuracy
- 25% watermarked data → 66.36% watermark information retained (still effective for detection)
- Higher ratio of watermarked speech → more complete watermark information

#### 3. Watermark Overwriting Attack

Attacker embeds his own watermark before conducting voice cloning attack.

**Results (Table V):**

Using existing audio watermarking (FSVC, RFDLM):

- Original watermark (wm1) can still be extracted (ACC = 100%)
- Attacker's watermark (wm2) fails to be extracted
- Reason: FSVC and RFDLM are fragile to voice cloning attacks

Using proposed method for overwriting:

- Default strategy fails against insider attacker
- **Solution**: Weighted embedding process controlled by watermark decoder + watermark overwriting distortion in distortion layer
- Enhanced model achieves 100% ACC against overwriting attacks (Table X)

#### 4. Audio Reconstruction-based Removal Attacks

**MelVAE Reconstruction:**

- Train reconstruction model with 10,000 watermarked-unwatermarked data pairs
- Supervised manner to transform watermarked to non-watermarked
- **Result**: Reconstruction produces poor quality speech, ACC still reaches 74.90%

**Pre-trained VAE Attack:**

- Use VAE from audio generation model trained on AudioSet, AudioCaps, Freesound, BBC Sound Effect library
- **Result**: VAE reconstruction has minimal effect on watermark (Average ACC: 100% → 99.98%)

#### 5. Identifying Watermark Location and Removing It

**Experiment (Figure 9):**

- Apply 10% frequency band masking at different locations
- Find watermark primarily embedded in medium-to-low frequency range (Positions 2-3)

**Adaptive Attack:**

- Mask medium-to-low frequency before voice cloning
- **Result**: Still cannot defeat method
  - Position 2 masking: 100% extraction accuracy
  - Position 3 masking: 92.14% extraction accuracy

**Increasing Mask Ratio (Figure 10):**

- As mask ratio increases 10% → 90%:
  - ACC degrades from 100% to ~70%
  - Audio quality destroyed by large margin (SECS from 1.0 to 0.1)

#### 6. Voice Cloning with Public Extractor

Attacker trains TTS model with domain adversarial loss to output unwatermarked data.

**Result:**

- Domain-adversarial training degrades TTS performance (SECS: 0.9014 → 0.8844)
- Method still achieves 100% extraction accuracy

#### 7. Combining Multiple Attack Strategies

Integration of diverse attack schemes: regular preprocessing, harmful preprocessing, domain-adversarial training, VAE reconstruction, watermark overwriting.

**General Finding:**

- More severe attack strategies destroy utility of voice cloning
- Proposed method still somewhat effective

**Example:**

- Resampling 16 kHz (pre) + MP3 compression 16 kbps (post)
- ACC: 100% → 99.94% (slight degradation)
- Quality: SECS 1.000 → 0.8575 (large degradation)

### F. Practicality in Real-world Services

Attacker may directly leverage real-world services to conduct voice cloning attacks efficiently. When collected voice samples are watermarked, we can extract watermark information from synthetic voice.

#### Real-world TTS Services Tested

**1. PaddleSpeech**

- Used through Baidu Paddle AI Studio platform
- Attacker can fine-tune speech synthesis model with just a few clicks
- Tested on: English and Chinese speakers
- Requires only 10 segments of target speaker's speech (within 10 seconds)

**2. Voice-Cloning-App**

- Released executable software
- Follow documentation for voice cloning
- Tested on: English speakers
- Requires only 10 segments of target speaker's speech

**Test Configuration:**

- Multiple speakers: p225-p230 from VCTK dataset (English)
- Chinese speakers: D4, D6, D7, D8, D11, D12 from THCHS30 test set
- 10 text segments as input for synthesized speech

#### Results (Table VI)

**PaddleSpeech:**

- Superior synthesized voice quality
- **Exceptional watermark extraction accuracy: 100%** for both English and Chinese

**Voice-Cloning-App:**

- Inferior synthesized voice quality
- **Satisfactory watermark extraction accuracy: ≥ 90%**

#### Real-world Voice Conversion Service

**so-vits-svc** (popular for singing song synthesis):

**Test Configuration:**

- 30 singing voices from Opencpop dataset (~5s per voice)
- Embed watermarks and train so-vits-svc
- Perform voice conversion on "Right Here Waiting" by Richard Marx
- Divide into 24 segments (10s per segment)
- Remove background music using Ultimate Vocal Remover

**Result:** 100% extraction accuracy for each segment

### G. Ablation Study

#### Influence of Watermark Bits

Tested different watermark lengths: 5, 10, 30, 60, 100, 200 bits  
Default attack model: VITS

![Figure 11: Fidelity with different bits](Fig 11)  
_Figure 11: The fidelity of our method with different embedded watermark bits._

**Fidelity Impact (Figure 11):**

- Embedding more bits leads to decreased fidelity
- Trend not significant, especially for timbre impact (SECS)
- Can flexibly choose embedding capacity for different scenarios

![Figure 12: ACC with different bits](Fig 12)  
_Figure 12: Watermark extraction accuracy with different embedded watermark bits._

**Extraction Accuracy (Figure 12):**

- As number of embedded bits increases, ACC stays near 100%
- Exception: 200 bits (extremely large), ACC still > 95%

#### Importance of Distortion Layer

Compared:

- **Full Model**: With distortion layer
- **DBWM (Distortion-Blind Watermarking Model)**: Without distortion layer

![Figure 13: Fidelity comparison](Fig 13)  
_Figure 13: Fidelity comparison between Full Model and DBWM._

**Findings:**

**Fidelity (Figure 13):**

- DBWM exhibits better fidelity compared to Full Model

**Robustness (Table VII):**

- DBWM robustness significantly decreases in regular and low-quality voice cloning attacks
- Framework without distortion layer can achieve certain robustness against specific attacks
- Appended distortion layer during training further enhances generalized robustness

**Conclusion:**

- Distortion layer is crucial for generalization across different voice cloning attacks
- Trade-off between fidelity and robustness

---

## VI. DISCUSSION

### A. Comparison with Existing Audio Watermarking Methods

Comprehensive comparison with existing watermarking schemes:

- **RFDLM**
- **FSVC**
- **The Proposed Method**

**Test Configuration:**

- Embed watermarks using each method
- Extract watermarks from synthesized speech based on TTS model trained on watermarked data
- Default attack model: VITS

**Results (Table VIII):**

| Method       | syn PESQ↑ | syn SECS↑ | wm SNR↑ | wm ACC↑    |
| ------------ | --------- | --------- | ------- | ---------- |
| FSVC         | 0.9949    | 0.9139    | 21.1282 | 0.5554 (×) |
| RFDLM        | 1.0303    | 0.9179    | 19.4668 | 0.5096 (×) |
| The Proposed | 1.0342    | 0.9085    | 28.1650 | 1.0000 (✓) |

**Conclusion:**

- Existing audio watermarking schemes cannot resist TTS model learning process
- Watermarks cannot be retained in synthesized speech
- Proposed scheme better retains watermark information

### B. Embedding Different Watermarks for Version Information

In practice, watermark may contain:

- **Static information**: Names, ownership
- **Dynamic information**: Versions, timestamps

**Approach:**

- Split watermark bit string into two parts:
  - Former part: Static information (e.g., ownership)
  - Latter part: Dynamic information (e.g., version)

**Test:**

- Watermark original audio with two watermarks
  - Former parts: Same
  - Latter parts: Randomly different
- Adopt VITS for voice cloning attacks

**Result:**

- Can extract former static information with 100% ACC
- Similarly, can replace version information with platform information to address multiple platforms issue

---

## VII. CONCLUSION

In the era of the Ear Economy, it is necessary to establish safeguards against the potential misuse of voice cloning technology. To this end, we propose a novel concept of **"Timbre Watermarking"**, based on which we design an end-to-end voice cloning detection framework.

### Key Technical Contributions

**1. Watermark Encoding:**

- Tailor watermark encoding with repeated embedding strategy
- Obtain inherent robustness against distortions in time domain

**2. Distortion Layer:**

- Investigate different voice cloning attacks and find their shared process:
  - Normalization distortion
  - Transformation distortion
  - Wave reconstruction distortion
- Incorporate them as distortion layer into framework
- Acquire generalization across different voice cloning attacks

### Experimental Validation

Extensive experiments demonstrate that the proposed "Timbre Watermarking" can:

1. **Achieve high robustness** against common speech preprocessing distortions such as cropping
2. **Withstand various voice cloning attacks** including:
   - Professional attacks (100% ACC)
   - Regular attacks (>99% ACC)
   - Low-quality attacks (100% ACC)
3. **Maintain usability in real-world services**:
   - PaddleSpeech (100% ACC)
   - Voice-Cloning-App (≥90% ACC)
   - so-vits-svc (100% ACC)
4. **Resist adaptive attacks** including:
   - Preprocessing attacks
   - Watermark overwriting
   - VAE reconstruction
   - Location-based removal
   - Combined strategies

### Ablation Studies

Explored:

- Influence of watermark bits (5-200 bits)
- Importance of distortion layer
- Skip concatenation effects
- Masking ratio impacts

### Future Impact

We expect our framework can shed light on future research of:

- Voice cloning detection
- Timbre protection
- Audio content security
- Digital rights management in Ear Economy

---

## ACKNOWLEDGEMENT

We thank anonymous reviewers for their constructive feedback. This work was supported in part by:

- Natural Science Foundation of China: Grants 62072421, 62002334, 62102386, 62121002, U20B2047
- Singapore Ministry of Education (MOE) AcRF Tier 2: MOE-T2EP20121-0006

---

_For appendix, additional experimental results, and supplementary materials, see [appendix.md](appendix.md)_

_For complete bibliography, see [references.md](references.md)_

_For detailed experimental tables, see [tables/](tables/)_
