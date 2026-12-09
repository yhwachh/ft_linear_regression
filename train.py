
import csv


# Lire les données du fichier CSV
def load_data(filename):
    km = []
    prices = []

    with open(filename, "r") as file:
        reader = csv.DictReader(file)

        for row in reader:
            km.append(float(row["km"]))
            prices.append(float(row["price"]))

    return km, prices


# Entraîner le modèle avec la descente de gradient
def train_model(km, prices, learning_rate, iterations):

    # Nombre de voitures
    m = len(km)

    # Mettre les kilomètres à une échelle plus petite
    x = [value / 100000 for value in km]

    # Initialiser les paramètres
    theta0 = 0.0
    theta1 = 0.0

    # Effectuer les itérations
    for _ in range(iterations):

        gradient0 = 0.0
        gradient1 = 0.0

        # Calculer les gradients
        for i in range(m):

            # Calculer le prix estimé
            estimate = theta0 + theta1 * x[i]

            # Calculer l'erreur
            error = estimate - prices[i]

            gradient0 += error
            gradient1 += error * x[i]

        # Calculer les corrections
        tmp_theta0 = learning_rate * gradient0 / m
        tmp_theta1 = learning_rate * gradient1 / m

        # Mettre à jour les paramètres
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    # Convertir theta1 pour les kilomètres bruts
    theta1 = theta1 / 100000

    return theta0, theta1


# Sauvegarder les paramètres
def save_thetas(theta0, theta1):
    with open("thetas.txt", "w") as file:
        file.write(str(theta0) + "\n")
        file.write(str(theta1) + "\n")


# Programme principal
if __name__ == "__main__":

    # Charger les données
    km, prices = load_data("data.csv")

    # Entraîner le modèle
    theta0, theta1 = train_model(
        km,
        prices,
        learning_rate=0.5,
        iterations=7500
    )

    # Sauvegarder les paramètres
    save_thetas(theta0, theta1)

    print("Entraînement terminé !")
    print("Theta0 :", theta0)
    print("Theta1 :", theta1)
