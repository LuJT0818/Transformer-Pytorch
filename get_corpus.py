import json

if __name__ == '__main__':
    files = ['train', 'dev', 'test']
    ch_path = 'corpus.ch'
    en_path = 'corpus.en'
    ch_lines = []
    en_lines = []

    for file in files:
        corpus = json.load(open('WMT18-English-Chinese-Machine-Translation-master/data/dataset/' + file + '.json',
                                'r', encoding='utf-8'))
        for item in corpus:
            en_lines.append(item[0] + '\n')
            ch_lines.append(item[1] + '\n')

    with open(ch_path, 'w', encoding='utf-8') as fch:
        fch.writelines(ch_lines)
    with open(en_path, 'w', encoding='utf-8') as fen:
        fen.writelines(en_lines)

    print("Lines of Chinese:", len(ch_lines))
    print("Lines of English:", len(en_lines))
    print("----------Get Corpus!-------------")