#include "attacks.h"
#include "zobrist.h"
#include "eval.h"
#include "uci.h"

int main() {
    Attacks::init();
    Zobrist::init();
    Eval::init();
    UCI::loop();
    return 0;
}
