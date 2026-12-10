"""Demo script."""
import time
import utils 
from pprint import pprint
import social_network

choice_prompt = """
Elija el programa a ejecutar:
0. Salir del menu
1. Grados de separacion entre dos usuarios
2. Vecinos de un usuario a k grados de separación
3. Cadena de amistad más sólida entre dos usuarios
4. Red troncal
5. Sugerencias de amistades para un usuario
6. Búsqueda de usuarios por prefijo 
7. Ranking de influencia 
8. Añadir amistad
9. Quitar amistad 
10. Sugerencias de amistad con ML (Node2Vec)
"""

def ask_int(prompt):
    while True:
        text = input(prompt)
        try:
            return int(text)
        except ValueError:
            print("Por favor, ingrese un número entero.")

def menu(sn):
    choice = None
    while choice != 0:
        choice = ask_int(choice_prompt)
        match choice:
            case 0:
                pass
            case 1:
                u1 = ask_int("Ingrese el id del usuario 1: ")
                u2 = ask_int("Ingrese el id del usuario 2: ")
                d = sn.degrees_of_separation(u1, u2)
                if d is not None:
                    print(f"Hay {d} grados de separación entre {u1} ({sn.network_users[u1].name}) y {u2} ({sn.network_users[u2].name})")
                else: 
                    print(f"Sin camino entre {u1} ({sn.network_users[u1].name}) y {u2} ({sn.network_users[u2].name})")
            case 2:
                u = ask_int("Ingrese el id del usuario: ")
                k = ask_int("Ingrese el número de grados de separación: ")
                neighbors = sn.kth_degree_neighbors(u, k)
                for n in neighbors:
                    print(f"El usuario {n} ({sn.network_users[n].name}) está a {neighbors[n]} grados del usuario {u} ({sn.network_users[u].name})")
            case 3:
                u1 = ask_int("Ingrese el id del usuario 1: ")
                u2 = ask_int("Ingrese el id del usuario 2: ")
                res = sn.strongest_chain(u1, u2)
                if res is not None:
                    m, p = res
                    print(f"La cadena de mayor sólidez que vincula al usuario {u1} con {u2} es {p}. \n Probabilidad de la presentación: {m:.2%}")
                else:
                    print(f"Sin camino entre {u1} ({sn.network_users[u1].name}) y {u2} ({sn.network_users[u2].name})")
            case 4:
                print("Los árboles troncales de la red están dados por: ")
                pprint(sn.backbone_network())
            case 5:
                u = ask_int("Ingrese el id del usuario: ")
                print(f"Las amistades sugeridas para el usuario {u} ({sn.network_users[u].name}) son: ")
                for s, c in sn.suggest_friends(u):
                    print(f"El usuario {s} ({sn.network_users[s].name}) pues tienen {c} amistades en común")
            case 6:
                pf = input("Ingrese el prefijo a buscar: ")
                print("Los usuarios cuyo nombre coincide son: ")
                for u in sn.search_by_name_prefix(pf):
                    print(f"El usuario {u} ({sn.network_users[u].name})")
            case 7: 
                k = ask_int("Ingrese el número de usuarios del ranking a consultar: ")
                for f, u in sn.influence_ranking(k):
                    print(f"El usuario {u} ({sn.network_users[u].name}) con {f} amigos")
            case 8:
                u1 = ask_int("Ingrese el id del usuario 1: ")
                u2 = ask_int("Ingrese el id del usuario 2: ")
                k = ask_int("Ingrese el número de interacciones: ")
                flag = sn.add_friendship(u1, u2, k)
                if flag:
                    print("Amistad añadida :)")
            case 9:
                u1 = ask_int("Ingrese el id del usuario 1: ")
                u2 = ask_int("Ingrese el id del usuario 2: ")
                flag = sn.remove_friendship(u1, u2)
                if flag:
                    print("Amistad eliminada :(")
                else:
                    print("No eran amigos")
            case 10:
                u = ask_int("Ingrese el id del usuario: ")
                suggestions = sn.suggest_friends_ml(u)
                if suggestions is None:
                    print(f"El usuario {u} ({sn.network_users[u].name}) no tiene amistades: Node2Vec no tiene información sobre él")
                else:
                    print(f"Amistades sugeridas por Node2Vec para el usuario {u} ({sn.network_users[u].name}): ")
                    for s, sim in suggestions:
                        print(f"El usuario {s} ({sn.network_users[s].name}), similitud {sim:.3f}")
            case _:
                print("Por favor ingrese una opción válida.")

if __name__ == "__main__":
    cli_args = utils.parse_cli_args()
    csvs = utils.get_csvs(cli_args)
    sn = social_network.SocialNetwork()
    sn.create_network(csvs)
    
    menu(sn)