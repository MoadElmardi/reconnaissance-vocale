import matplotlib.pyplot as plt
import numpy as np

# Matrice issue de ton message
# rows = true labels (yes, no, stop)
# cols = predicted labels (yes, no, stop, unknown)
cm = np.array([
    [761, 24, 1, 3],
    [288, 474, 8, 5],
    [189, 270, 344, 6]
])

true_labels = ["yes", "no", "stop"]
pred_labels = ["yes", "no", "stop", "unknown"]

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
