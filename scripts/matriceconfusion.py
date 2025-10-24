import matplotlib.pyplot as plt
import numpy as np

# Matrice issue de ton message
# rows = true labels (yes, no, stop)
# cols = predicted labels (yes, no, stop, unknown)
cm = np.array([
    [741, 57, 52, 7, 0, 14, 16, 0, 16, 0, 0],
    [32, 694, 40, 11, 0, 11, 12, 4, 3, 0, 0],
    [5, 27, 695, 16, 0, 43, 27, 2, 11, 0, 0],
    [95, 47, 84, 573, 0, 47, 80, 2, 18, 0, 0],
    [11, 20, 48, 3, 0, 5, 59, 0, 4, 0, 0],
    [76, 21, 27, 33, 0, 322, 32, 1, 8, 0, 0],
    [49, 37, 55, 69, 0, 81, 376, 2, 20, 0, 0],
    [93, 26, 17, 73, 0, 53, 63, 345, 5, 0, 0],
    [4, 62, 87, 70, 0, 55, 5, 2, 91, 0, 0],
    [91, 59, 24, 95, 0, 6, 8, 53, 46, 0, 0],
])

true_labels = ["yes", "no", "stop", "bed", "happy", "cat", "dog", "two", "four", "marvin"]
pred_labels = ["yes", "no", "stop", "bed", "happy", "cat", "dog", "two", "four", "marvin", "unknown"]

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(cm, cmap="Blues")

# Titre et axes
ax.set_xticks(np.arange(len(pred_labels)))
ax.set_yticks(np.arange(len(true_labels)))
ax.set_xticklabels(pred_labels)
ax.set_yticklabels(true_labels)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")

# Affichage des valeurs
for i in range(len(true_labels)):
    for j in range(len(pred_labels)):
        ax.text(j, i, cm[i, j],
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")

ax.set_title("Matrice de confusion\n(lignes = vrai, colonnes = prédit)")
ax.set_xlabel("Classe prédite")
ax.set_ylabel("Classe réelle")

fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()
