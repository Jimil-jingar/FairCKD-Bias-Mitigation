# FairCKD: setting up Jimil's laptop from the pendrive

Saari files pendrive ke ek folder mein hain: **`FairCKD_for_Jimil`**. Claude ki zaroorat nahi hai, sab double-click se chalta hai.

## A. Aapke laptop par (pendrive banana)
1. Pendrive lagao (kam se kam 4 GB).
2. `FairCKD` folder mein **`make_pendrive.bat`** double-click karo, aur pendrive ka drive letter type karo (jaise `E`).
3. Pendrive par ye ban jayega:
   ```
   FairCKD_for_Jimil\
     FairCKD\                  ← poora project (code, data, models, results, notebooks, website, Git history)
     Q1 Paper (upgrade-10)\    ← paper outline, figures, tables, TRIPOD, thesis material
     READ_ME_FIRST.md          ← yahi guide
     wheelhouse\  Installers\  vscode-extensions\   ← sirf tab, jab offline pack banaya ho
   ```

## B. Jimil ke laptop par (sirf ek baar, ~15-20 min)
1. Pendrive se **poora `FairCKD_for_Jimil` folder** copy karo, jaise `D:\FairCKD_for_Jimil`. Path chhota rakho, aur usme spaces na hon to behtar.
2. **Python 3.13** install karo. Agar pehle se hai to ye step chhod do.
   - Installer: `Installers\python-3.13…exe`, ya python.org
   - ⚠️ Pehli screen par **"Add python.exe to PATH"** zaroor tick karna.
3. **VS Code** install karo (`Installers\VSCodeUserSetup…exe`). Install ke dauraan "Add to PATH" tick karna.
4. *(Optional)* **DBeaver** install karo, agar database VS Code ke bahar dikhana ho.
5. `FairCKD` folder mein **`setup_new_laptop.bat`** double-click karo. Ye khud karega:
   - project ka alag environment banana (`.venv`), taaki laptop ka baaki Python disturb na ho
   - **exact wahi library versions** install karna jo is laptop par test hue the (`requirements-lock.txt`)
   - saare 40 saved models check karna. Koi load na ho to khud dobara train karega.
   - database banana, VS Code extensions install karna, aur 38 tests chalana
   - end mein dikhega: **`SETUP COMPLETE`** ✅

## C. Har baar demo se pehle (~1 min)
1. **`start.bat`** double-click. Do kaali windows khulengi (API + app), **inhe band mat karna**. Browser mein app aur PWA khul jayenge.
2. **VS Code** kholo → File → Open Folder → `FairCKD`. Python interpreter poochhe to **`.venv`** chuno.
3. Demo order: `docs\DEMO_CHECKLIST.md`

## D. Agar error aaye
| Message | Kya karna hai |
|---|---|
| `Python 3.13 was not found` | Python 3.13 install karo, "Add to PATH" tick karke. Phir setup dobara chalao. |
| `pip install` fail (internet nahi) | Pendrive mein `wheelhouse` folder hona chahiye. Ya internet on karke setup dobara chalao. |
| `models still broken` | `.venv\Scripts\python.exe scripts\rebuild_models.py` chalao, phir setup dobara. |
| Test fail | Setup dobara chalao. Phir bhi fail ho to red line ka photo lekar bhejo. |
| `start.bat`: port already in use | Purani kaali windows band karo, phir dobara chalao. |
| Notebook mein "kernel" poochhe | **FairCKD (.venv)** chuno. |

Setup ek baar chalana kaafi hai. Dobara chalane se kuch kharab nahi hota, wo bas check karke aage badh jata hai.
