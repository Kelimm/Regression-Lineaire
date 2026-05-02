# Régression Linéaire : Descente de Gradient avec numpy
Ce projet implémente un modèle de **Régression Linéaire** simple en utilisant uniquement **NumPy**. L'objectif est de démontrer visuellement comment l'algorithme de la **Descente de Gradient** permet d'ajuster une droite de prédiction à un nuage de points.

## 2 Cas :
1. **Cas Idéal** : Ajustement sur une droite parfaite ($y = -3x + 8$) choisi arbitrairement.
2. **Cas Bruité** : Ajustement sur un nuage de point aléatoire.

## Formules Mathématique :
### 1. Modèle de prédiction
La prédiction simplement est basée sur l'équation d'une droite affine :
$$y_{pred} = w \cdot x + b$$
Où :
*   $w$ est le **poids** (pente).
*   $b$ est le **biais** (ordonnée à l'origine).

### 2. Fonction de Coût (Erreur Quadratique Moyenne)
Pour mesurer la performance, on calcule la **MSE (Mean Squared Error)** :
$$MSE = \frac{1}{n} \sum_{i=1}^{n} (y_{pred} - y_{true})^2$$

### 3. Gradients 
Pour savoir comment modifier $w$ et $b$, on calcule les gradients de la perte :
$$\frac{\partial MSE}{\partial w} = \frac{2}{n} \sum_{i=1}^{n} x \cdot (y_{pred} - y_{true})$$
$$\frac{\partial MSE}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} (y_{pred} - y_{true})$$

### 4. Mise à jour des paramètres
Les paramètres sont ajustés à chaque itération selon le **Learning Rate** ($\alpha$) :
$$w = w - \alpha \cdot \text{grad}_w$$
$$b = b - \alpha \cdot \text{grad}_b$$

---

### Cas Idéal :
<img width="685" height="456" alt="image" src="https://github.com/user-attachments/assets/9fb5db42-3659-4329-8a77-516923859636" />

### Cas Bruité :
<img width="682" height="456" alt="image" src="https://github.com/user-attachments/assets/2a762d5d-b3ed-49a4-ae80-5dff9e70c178" />
