
import csv


# ============================================================
# 1. CHARGER LES DONNEES DU FICHIER CSV
# ============================================================

def load_data(filename):

    # Deux listes vides pour stocker les données :
    # km = les kilométrages des voitures
    # prices = les prix réels des voitures
    km = []
    prices = []

    # Ouvrir le fichier CSV en mode lecture ("r")
    # Le mot "with" permet de fermer automatiquement le fichier
    with open(filename, "r") as file:

        # DictReader lit le CSV sous forme de dictionnaires
        # Chaque colonne est accessible avec son nom :
        # row["km"] et row["price"]
        reader = csv.DictReader(file)

        # Parcourir chaque ligne du fichier CSV
        for row in reader:

            # Récupérer le kilométrage
            # float() transforme le texte en nombre décimal
            # append() ajoute la valeur dans la liste km
            km.append(float(row["km"]))

            # Récupérer le prix réel de la voiture
            # Le stocker dans la liste prices
            prices.append(float(row["price"]))

    # Retourner les deux listes pour les utiliser ailleurs
    return km, prices


# ============================================================
# 2. ENTRAINER LE MODELE AVEC LA DESCENTE DE GRADIENT
# ============================================================

def train_model(km, prices, learning_rate, iterations):

    # len() retourne le nombre de voitures dans notre dataset
    # m représente le nombre total de données d'entraînement
    m = len(km)

    # NORMALISATION :
    # Diviser les kilomètres par 100000 pour réduire leur échelle
    # Exemple : 240000 devient 2.4
    # Cela facilite les calculs des gradients et l'apprentissage
    x = [value / 100000 for value in km]

    # INITIALISATION DES PARAMETRES :
    # theta0 = ordonnée à l'origine de notre droite
    # theta1 = pente de notre droite
    # On commence avec 0 car le modèle ne connaît pas encore
    # les bons paramètres
    theta0 = 0.0
    theta1 = 0.0

    # APPRENTISSAGE :
    # Répéter la descente de gradient plusieurs fois
    # iterations correspond au nombre de répétitions
    # "_" signifie qu'on n'a pas besoin du numéro de répétition
    for _ in range(iterations):

        # Initialiser les gradients à zéro à chaque itération
        # Ils vont accumuler les erreurs de toutes les voitures
        # gradient0 sert à corriger theta0
        # gradient1 sert à corriger theta1
        gradient0 = 0.0
        gradient1 = 0.0

        # PARCOURIR TOUTES LES VOITURES :
        # range(m) permet de parcourir les m voitures
        # i représente l'index de la voiture actuelle
        for i in range(m):

            # CALCULER LE PRIX ESTIME :
            # Formule de la régression linéaire :
            # estimate = theta0 + theta1 * x
            # On utilise le kilométrage normalisé x[i]
            estimate = theta0 + theta1 * x[i]

            # CALCULER L'ERREUR :
            # Comparer le prix estimé avec le prix réel
            # Erreur positive = prix surestimé
            # Erreur négative = prix sous-estimé
            # Erreur nulle = prédiction exacte
            error = estimate - prices[i]

            # CALCULER LES GRADIENTS :

            # Additionner les erreurs pour calculer
            # le gradient qui permettra de corriger theta0
            gradient0 += error

            # Multiplier chaque erreur par le kilométrage normalisé
            # Cela permet de calculer le gradient de theta1
            # car theta1 représente la pente de la droite
            gradient1 += error * x[i]

        # CALCULER LES CORRECTIONS :

        # Calculer la correction de theta0
        # learning_rate = vitesse d'apprentissage
        # gradient0 = somme des erreurs
        # m = nombre de voitures
        # On divise par m pour obtenir la moyenne
        tmp_theta0 = learning_rate * gradient0 / m

        # Calculer la correction de theta1
        # Même principe, mais avec le gradient de theta1
        tmp_theta1 = learning_rate * gradient1 / m

        # METTRE A JOUR LES PARAMETRES :

        # Soustraire la correction à theta0
        # Cela permet de déplacer progressivement la droite
        # dans la direction qui réduit l'erreur
        theta0 -= tmp_theta0

        # Soustraire la correction à theta1
        # On ajuste ainsi la pente de notre droite
        theta1 -= tmp_theta1

    # REMETTRE THETA1 A L'ECHELLE DES KILOMETRES ORIGINAUX :
    # Pendant l'apprentissage, les kilomètres ont été divisés
    # par 100000.
    # On divise donc theta1 par 100000 pour pouvoir utiliser
    # directement les kilomètres originaux dans predict.py
    theta1 = theta1 / 100000

    # Retourner les paramètres appris par le modèle
    return theta0, theta1


# ============================================================
# 3. SAUVEGARDER LES PARAMETRES DU MODELE
# ============================================================

def save_thetas(theta0, theta1):

    # Ouvrir ou créer thetas.txt en mode écriture ("w")
    with open("thetas.txt", "w") as file:

        # Transformer theta0 en texte et l'écrire dans le fichier
        # "\n" permet de passer à la ligne suivante
        file.write(str(theta0) + "\n")

        # Transformer theta1 en texte et l'écrire à la ligne suivante
        file.write(str(theta1) + "\n")


# ============================================================
# 4. PROGRAMME PRINCIPAL
# ============================================================

# Cette condition vérifie que le fichier est exécuté directement
# et non importé comme un module dans un autre fichier
if __name__ == "__main__":

    # CHARGER LES DONNEES :
    # Appeler load_data() pour récupérer les kilomètres et les prix
    km, prices = load_data("data.csv")

    # LANCER L'APPRENTISSAGE :
    # Envoyer les données au modèle
    # learning_rate = 0.5 : vitesse d'apprentissage
    # iterations = 7500 : nombre de répétitions
    # Récupérer les deux paramètres appris
    theta0, theta1 = train_model(
        km,
        prices,
        learning_rate=0.5,
        iterations=7500
    )

    # SAUVEGARDER LES PARAMETRES :
    # Enregistrer theta0 et theta1 dans thetas.txt
    # Pour pouvoir les réutiliser dans predict.py
    save_thetas(theta0, theta1)

    # AFFICHER LES RESULTATS DE L'APPRENTISSAGE
    print("Entraînement terminé !")
    print("Theta0 :", theta0)
    print("Theta1 :", theta1)

