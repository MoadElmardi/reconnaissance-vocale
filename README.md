# Description

Ce projet est une reconnaissance vocale des mots chiffrés en TFHE. L’implémentation repose sur trois composantes principales :
1.	Extraction de caractéristiques acoustiques (MFCC)
2.	Apprentissage de règles de classification en clair
3.	Evaluation chiffrée des règles via TFHE

Le dataset utilisé est [_Speech Commands_](https://www.tensorflow.org/datasets/catalog/speech_commands?hl=fr) de _Tenserflow_. Il contient un ensemble de données audio (.wav) de mots parlés. Les mots utilisés dans le test de ce projet sont:
- yes
- no
- stop
- bed
- happy
- cat
- dog
- two
- four
- marvin

# Usage

Il faut tout d'abord télécharger le dataset en utilisant la commande (dans un environnement Linux) `wget http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz`. Ensuite, il faut décompresser le téléchargé dans un dossier data à déposer dans la racine du projet. 

Pour l'exécution, il faut commencer par le script _pretraitement.py_ qui doit appliquer la MFCC et construire le dossier _out_ dans la racine. Ensuite exécuter le script _apprentissageauto.py_ qui réalise l'apprentissage des règles de classification et crée le dossier _règles_ dans la racine, et enfin faire tourner le _main.rs_ avec la commande `cargo run --release`.

