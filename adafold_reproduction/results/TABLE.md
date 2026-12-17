# How closely did the two halves of the square overlap?

We folded each simulated square in half and let it settle. The overlap score is the area covered by both halves divided by the area covered by either half, measured from above. A score of 1 means complete overlap.

The first group contains ten new fabric settings. The second contains nine settings from the earlier pilot. Each pair of methods below starts from the same cloth state. For controllers that choose moves while folding we average repeat planning runs within each fabric before comparing fabrics.

## Ten new fabric settings

| What the robot used | Average final overlap |
| --- | ---: |
| Follow the triangular path with an 8 cm lift | 0.4061 |
| Use the path chosen in the earlier pilot on every cloth | 0.7123 |
| Use AdaFold to observe the cloth and plan again during the fold | 0.7783 |
| Give AdaFold extra training using feedback during the fold | 0.7865 |
| Use the equally trained model with this cloth’s lift video | 0.7750 |
| Give the video model a different cloth’s lift video | 0.7797 |

| Difference in average overlap | Change | 95% interval |
| --- | ---: | ---: |
| AdaFold compared with the triangular path | +0.3722 | [+0.3414, +0.3980] |
| AdaFold compared with the single path chosen in the pilot | +0.0661 | [-0.0281, +0.1658] |
| Giving the model the correct video compared with equally trained feedback alone | -0.0116 | [-0.0334, +0.0080] |
| Giving the video model the correct cloth’s recording compared with another cloth’s recording | -0.0047 | [-0.0255, +0.0146] |

## Nine previously examined settings

| What the robot used | Average final overlap |
| --- | ---: |
| Follow the triangular path with an 8 cm lift | 0.4096 |
| Use the path chosen in the earlier pilot on every cloth | 0.7188 |
| Use AdaFold to observe the cloth and plan again during the fold | 0.7744 |
| Give AdaFold extra training using feedback during the fold | 0.7794 |
| Use the equally trained model with this cloth’s lift video | 0.7581 |
| Give the video model a different cloth’s lift video | 0.7715 |

| Difference in average overlap | Change | 95% interval |
| --- | ---: | ---: |
| AdaFold compared with the triangular path | +0.3649 | [+0.2838, +0.4429] |
| AdaFold compared with the single path chosen in the pilot | +0.0557 | [-0.0283, +0.1416] |
| Giving the model the correct video compared with equally trained feedback alone | -0.0213 | [-0.0684, +0.0226] |
| Giving the video model the correct cloth’s recording compared with another cloth’s recording | -0.0134 | [-0.0660, +0.0338] |

A positive change means the first method listed produced more overlap. Each interval resamples whole fabric settings. For the two prescribed paths, the simulator executed each path once from each saved starting state. The video comparison on new fabrics gave no clear advantage to recording the correct cloth.
