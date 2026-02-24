# Learning Probability Density Function using GAN

This project estimates the probability density function (PDF) of transformed NO₂ air quality data using a Generative Adversarial Network (GAN). The model learns the distribution directly from data samples without assuming any predefined probability distribution.

---

## Dataset

Source: India Air Quality Data  
https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data

Feature used: **NO₂ concentration (`no2` column)**

---

## Transformation Parameters (a_r, b_r)

Roll Number: **102303391**

a_r = 0.5 (r mod 7) = **2**  
b_r = 0.3 ((r mod 5) + 1) = **0.6**

### Transformation Function

z = x + 2 sin(0.6x)

This transformation introduces a nonlinear variation in the NO₂ values before learning the distribution.

---

## GAN Architecture Description

The Generative Adversarial Network consists of two neural networks trained simultaneously.

### Generator
- Input: random noise sampled from normal distribution N(0,1)
- Fully connected layers with LeakyReLU activation
- Output: synthetic z values
- Objective: generate samples that resemble real transformed data

### Discriminator
- Input: real transformed samples and generated samples
- Fully connected layers with LeakyReLU activation
- Output: probability that input sample is real
- Objective: distinguish real samples from generated samples

### Training Process
The generator attempts to fool the discriminator by producing realistic samples, while the discriminator improves its ability to detect fake samples. Through this adversarial process, the generator learns the underlying data distribution.

---

## PDF Plot Obtained from GAN Samples

The trained generator produces a large number of synthetic samples.  
The probability density function is estimated using:

- Histogram density estimation  
- Kernel Density Estimation (KDE)

The histogram shows the distribution of generated samples, while the KDE curve provides a smooth approximation of the learned PDF.
<img width="600" height="403" alt="Screenshot 2026-02-25 at 12 33 22 AM" src="https://github.com/user-attachments/assets/97943d3e-6da9-429b-9371-eb1d3fc1fc7f" />

---

## Observations

### Mode Coverage
The GAN successfully captures the dominant peak of the distribution. The main mode is clearly visible, showing that the generator learned the most frequent region of the data.

### Training Stability
Training remained stable without major oscillations or divergence. The generator and discriminator improved together, allowing realistic sample generation.

### Quality of Generated Distribution
The generated samples closely resemble the transformed data distribution. The KDE curve aligns well with the histogram, indicating accurate learning of the probability density.

---

---

## Technologies Used

- Python  
- PyTorch  
- NumPy & Pandas  
- Matplotlib  
- SciPy (KDE)

