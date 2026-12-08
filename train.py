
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


# Normaliser les kilométrages
def normalize_km(km):
    return [value / 100000 for value in km]


# Entraîner le modèle avec la descente de gradient
def train_model(km, prices, learning_rate, iterations):

    m = len(km)

    # Initialiser les paramètres
    theta0 = 0.0
    theta1 = 0.0

    # Effectuer les itérations
    for _ in range(iterations):

        gradient0 = 0.0
        gradient1 = 0.0

        # Calculer les erreurs
        for i in range(m):

            estimate = theta0 + theta1 * km[i]
            error = estimate - prices[i]

            gradient0 += error
            gradient1 += error * km[i]

        # Calculer les corrections
        tmp_theta0 = learning_rate * gradient0 / m
        tmp_theta1 = learning_rate * gradient1 / m

        # Mettre à jour les paramètres
        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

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

    # Normaliser les kilomètres
    km = normalize_km(km)

    # Paramètres d'apprentissage
    learning_rate = 0.01
    iterations = 10000

    # Entraîner le modèle
    theta0, theta1 = train_model(
        km,
        prices,
        learning_rate,
        iterations
    )

    # Sauvegarder les résultats
    save_thetas(theta0, theta1)

    print("Entraînement terminé !")
    print("Theta0 :", theta0)
    print("Theta1 :", theta1)
