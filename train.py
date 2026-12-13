
import csv


# On récupère les kilomètres et les prix depuis le fichier data.csv
def load_data(filename):

    # On va mettre les kilomètres et les prix dans deux listes séparées
    km = []
    prices = []

    # On ouvre le fichier pour lire les données
    with open(filename, "r") as file:
        reader = csv.DictReader(file)

        # On parcourt chaque voiture du fichier
        for row in reader:
            km.append(float(row["km"]))
            prices.append(float(row["price"]))

    # On renvoie les deux listes pour pouvoir les utiliser pendant l'entraînement
    return km, prices


# Ici, on apprend au modèle à estimer le prix d'une voiture
def train_model(km, prices, learning_rate, iterations):

    # Nombre de voitures dans notre fichier
    m = len(km)

    # Les kilomètres sont assez grands, donc on les réduit
    # pour faciliter les calculs pendant l'apprentissage
    x = [value / 100000 for value in km]

    # Au départ, le modèle ne connaît pas encore la bonne droite
    # On commence donc avec deux paramètres à zéro
    theta0 = 0.0
    theta1 = 0.0

    # On répète l'apprentissage plusieurs fois pour améliorer les paramètres
    for _ in range(iterations):

        # On remet les erreurs à zéro avant de passer aux voitures
        gradient0 = 0.0
        gradient1 = 0.0

        # On regarde chaque voiture pour voir si notre estimation est correcte
        for i in range(m):

            # Le modèle calcule un prix estimé avec les paramètres actuels
            estimate = theta0 + theta1 * x[i]

            # On compare le prix estimé avec le vrai prix de la voiture
            error = estimate - prices[i]

            # On additionne les erreurs pour savoir comment corriger theta0
            gradient0 += error

            # Ici, on tient aussi compte du kilométrage
            # pour savoir comment ajuster la pente de notre droite
            gradient1 += error * x[i]

        # On calcule les corrections à appliquer aux deux paramètres
        # Le learning_rate contrôle la taille de chaque correction
        tmp_theta0 = learning_rate * gradient0 / m
        tmp_theta1 = learning_rate * gradient1 / m

        # On ajuste les paramètres pour essayer de réduire les erreurs
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    # On a travaillé avec des kilomètres réduits pendant l'apprentissage.
    # On remet donc theta1 à l'échelle des kilomètres d'origine
    # pour pouvoir l'utiliser directement dans predict.py
    theta1 = theta1 / 100000

    # On renvoie les deux paramètres appris
    return theta0, theta1


# On enregistre les paramètres pour ne pas avoir à refaire l'entraînement
# à chaque fois qu'on veut estimer un prix
def save_thetas(theta0, theta1):

    # On crée le fichier thetas.txt (ou on remplace son contenu s'il existe déjà)
    with open("thetas.txt", "w") as file:

        # On enregistre les deux paramètres, chacun sur sa propre ligne
        file.write(str(theta0) + "\n")
        file.write(str(theta1) + "\n")


# Cette partie se lance uniquement quand on exécute train.py directement
if __name__ == "__main__":

    # On commence par récupérer les données du fichier CSV
    km, prices = load_data("data.csv")

    # On lance l'apprentissage avec nos paramètres choisis
    # Ici, on utilise un learning rate de 0.5 et 7500 répétitions
    theta0, theta1 = train_model(
        km,
        prices,
        learning_rate=0.5,
        iterations=7500
    )

    # Une fois l'apprentissage terminé, on sauvegarde les paramètres
    save_thetas(theta0, theta1)

    # On affiche les résultats pour vérifier que l'entraînement s'est bien passé
    print("Entraînement terminé !")
    print("Theta0 :", theta0)
    print("Theta1 :", theta1)


