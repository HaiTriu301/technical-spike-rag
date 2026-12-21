# bm25 và dense:bge-m3_cfull: ví dụ thắng thua

## bm25 thắng

### 1. (squad) Who ruined Roussel de Bailleul's plans for an independent state?

- **Đoạn đúng:** Normans
- **bm25** Recall@5 = 1.00, top-3: Normans | Tour de Capo di Feno | Namibia
- **dense:bge-m3_cfull** Recall@5 = 0.00, top-3: Napoleon | Wassoulou Empire | Gaullism
- **Giải thích (bạn tự viết):** 

### 2. (squad) What is another term for excessive compression?

- **Đoạn đúng:** Steam engine
- **bm25** Recall@5 = 1.00, top-3: Steam engine | Data compression | Term of office
- **dense:bge-m3_cfull** Recall@5 = 0.00, top-3: Test compression | Preterm birth | Circumlocution
- **Giải thích (bạn tự viết):** 

### 3. (hotpotqa) Which of these artist lives closer to Canada, Koshi Inaba or Jonathan Davis?

- **Đoạn đúng:** Koshi Inaba | Jonathan Davis
- **bm25** Recall@5 = 1.00, top-3: Koshi Inaba | Jonathan Davis and the SFA | Jonathan Davis
- **dense:bge-m3_cfull** Recall@5 = 0.50, top-3: Koshi Inaba | Singing Bird | Jonathan Davis and the SFA
- **Giải thích (bạn tự viết):** 

### 4. (hotpotqa) What is the name of shipping magnate Mærsk Mc-Kinney Møller' father?

- **Đoạn đúng:** Mærsk Mc-Kinney Møller | Møller Centre
- **bm25** Recall@5 = 1.00, top-3: Mærsk Mc-Kinney Møller | Møller Centre | Peter Mærsk Møller
- **dense:bge-m3_cfull** Recall@5 = 0.50, top-3: Mærsk Mc-Kinney Møller | Peter Mærsk Møller | Arnold Peder Møller
- **Giải thích (bạn tự viết):** 

### 5. (hotpotqa) What year did Guns N Roses perform a promo for a movie starring Arnold Schwarzenegger as a former New York Police detective?

- **Đoạn đúng:** End of Days (film) | Oh My God (Guns N' Roses song)
- **bm25** Recall@5 = 1.00, top-3: End of Days (film) | Oh My God (Guns N' Roses song) | Guns N' Roses discography
- **dense:bge-m3_cfull** Recall@5 = 0.50, top-3: Arnold Schwarzenegger filmography | Last Action Hero | Steven Adler
- **Giải thích (bạn tự viết):** 

## dense:bge-m3_cfull thắng

### 1. (hotpotqa) Who sparked the 972 unrest in Lithuanian SSR?

- **Đoạn đúng:** Romas Kalanta | 1972 unrest in Lithuania
- **bm25** Recall@5 = 0.50, top-3: 1972 unrest in Lithuania | Sovetskaya Litva | Lithuanian Academy of Sciences
- **dense:bge-m3_cfull** Recall@5 = 1.00, top-3: 1972 unrest in Lithuania | Romas Kalanta | Dissolution of the Soviet Union
- **Giải thích (bạn tự viết):** 

### 2. (hotpotqa) Which film was released first, The Watercolor or Pokémon: Arceus and the Jewel of Life?

- **Đoạn đúng:** Pokémon: Arceus and the Jewel of Life | The Watercolor
- **bm25** Recall@5 = 0.50, top-3: Giratina | Pokémon: Arceus and the Jewel of Life | Pokémon: Lucario and the Mystery of Mew
- **dense:bge-m3_cfull** Recall@5 = 1.00, top-3: Pokémon: Arceus and the Jewel of Life | The Watercolor | Pokémon: Lucario and the Mystery of Mew
- **Giải thích (bạn tự viết):** 

### 3. (musique) Who played who sang is she really going out with him in the performer of Anthology movie?

- **Đoạn đúng:** The Jacksons: An American Dream | Anthology (Michael Jackson album) | Is She Really Going Out with Him?
- **bm25** Recall@5 = 0.33, top-3: Is She Really Going Out with Him? | Teheran 43 | Chiwetalu Agu
- **dense:bge-m3_cfull** Recall@5 = 0.67, top-3: Remember When: The Anthology | Is She Really Going Out with Him? | Anthology (Michael Jackson album)
- **Giải thích (bạn tự viết):** 

### 4. (hotpotqa) What cover for the main game of NBA 2K16 earned a gold medal playing with Team USA at the 2012 Summer Olympics?

- **Đoạn đúng:** Anthony Davis (basketball) | NBA 2K16
- **bm25** Recall@5 = 0.50, top-3: Anthony Davis (basketball) | Liam de Young | Robert Hammond
- **dense:bge-m3_cfull** Recall@5 = 1.00, top-3: NBA 2K16 | NBA 2K17 | NBA 2K15
- **Giải thích (bạn tự viết):** 

### 5. (musique) In what region of the country where Lam Dong is located is John Phan's birthplace?

- **Đoạn đúng:** South Central Coast | John Phan | Lâm Đồng Province
- **bm25** Recall@5 = 0.33, top-3: Tourism in Nepal | John Phan | Rhône-Alpes
- **dense:bge-m3_cfull** Recall@5 = 0.67, top-3: John Phan | Ban Pha Tang | Lâm Đồng Province
- **Giải thích (bạn tự viết):** 
