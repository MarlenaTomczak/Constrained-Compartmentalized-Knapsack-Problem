#include <ilcplex/ilocplex.h>

#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <filesystem>

ILOSTLBEGIN

// ======================================================
// DATA STRUCTURES
// ======================================================

struct Item {
    int id;
    int classId;
    double length;
    double value;
    int demand;
};

struct ItemClass {
    int id;
    double minCapacity;
    double maxCapacity;
    double cost;
    double fixedLoss;

    std::vector<int> itemIndices;
};

// ======================================================
// CSV HELPERS
// ======================================================

static std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    size_t end = s.find_last_not_of(" \t\r\n");

    return (start == std::string::npos)
        ? ""
        : s.substr(start, end - start + 1);
}

static std::vector<std::string> splitCSV(const std::string& line) {
    std::vector<std::string> tokens;

    std::stringstream ss(line);
    std::string tok;

    while (std::getline(ss, tok, ',')) {
        tokens.push_back(trim(tok));
    }

    return tokens;
}

// ======================================================
// LOAD CLASSES
// ======================================================

static std::vector<ItemClass> loadClasses(const std::string& filename) {

    std::ifstream f(filename);

    if (!f.is_open()) {
        throw std::runtime_error("Cannot open classes file: " + filename);
    }

    std::vector<ItemClass> classes;

    std::string line;
    bool firstLine = true;

    while (std::getline(f, line)) {

        if (trim(line).empty())
            continue;

        auto tok = splitCSV(line);

        if (firstLine) {
            firstLine = false;

            try {
                int dummy = std::stoi(tok[0]);
                (void)dummy;
            }
            catch (...) {
                continue;
            }
        }

        if (tok.size() < 5)
            continue;

        ItemClass cls;

        cls.id = std::stoi(tok[0]);
        cls.minCapacity = std::stod(tok[1]);
        cls.maxCapacity = std::stod(tok[2]);
        cls.cost = std::stod(tok[3]);
        cls.fixedLoss = std::stod(tok[4]);

        classes.push_back(cls);
    }

    if (classes.empty()) {
        throw std::runtime_error("No classes loaded.");
    }

    std::cout << "Loaded " << classes.size()
        << " classes from " << filename << "\n";

    return classes;
}

// ======================================================
// LOAD ITEMS
// ======================================================

static std::vector<Item> loadItems(const std::string& filename) {

    std::ifstream f(filename);

    if (!f.is_open()) {
        throw std::runtime_error("Cannot open items file: " + filename);
    }

    std::vector<Item> items;

    std::string line;
    bool firstLine = true;

    while (std::getline(f, line)) {

        if (trim(line).empty())
            continue;

        auto tok = splitCSV(line);

        if (firstLine) {
            firstLine = false;

            try {
                int dummy = std::stoi(tok[0]);
                (void)dummy;
            }
            catch (...) {
                continue;
            }
        }

        if (tok.size() < 5)
            continue;

        Item item;

        item.id = std::stoi(tok[0]);
        item.classId = std::stoi(tok[1]);
        item.length = std::stod(tok[2]);
        item.value = std::stod(tok[3]);
        item.demand = std::stoi(tok[4]);

        items.push_back(item);
    }

    if (items.empty()) {
        throw std::runtime_error("No items loaded.");
    }

    std::cout << "Loaded " << items.size()
        << " items from " << filename << "\n";

    return items;
}

// ======================================================
// SOLVER
// ======================================================

class CompartmentalizedKnapsack {

private:

    IloEnv env;
    IloModel model;
    IloCplex cplex;

    double knapsackCapacity;

    std::vector<Item> items;
    std::vector<ItemClass> classes;

    int numClasses;

    // a[k][s][i]
    IloArray<IloArray<IloNumVarArray>> a;

    // delta[k][s]
    IloArray<IloNumVarArray> delta;

    std::vector<int> maxCompartments;

public:

    CompartmentalizedKnapsack(
        double L,
        std::vector<Item> items_,
        std::vector<ItemClass> classes_)
        :
        model(env),
        cplex(model),
        knapsackCapacity(L),
        items(std::move(items_)),
        classes(std::move(classes_)),
        numClasses((int)classes.size())
    {
        // Link items to classes

        for (int idx = 0; idx < (int)items.size(); idx++) {

            for (auto& cls : classes) {

                if (cls.id == items[idx].classId) {
                    cls.itemIndices.push_back(idx);
                    break;
                }
            }
        }

        cplex.setOut(env.getNullStream());
    }

    ~CompartmentalizedKnapsack() {
        env.end();
    }

    // ==================================================
    // BUILD MODEL
    // ==================================================

    void buildModel() {

        std::cout << "\nBuilding model...\n";

        // Max compartments

        for (const auto& cls : classes) {

            int mc = (int)std::floor(
                knapsackCapacity / cls.minCapacity
            );

            maxCompartments.push_back(mc);

            std::cout
                << "Class "
                << cls.id
                << " -> max compartments = "
                << mc
                << "\n";
        }

        // Variables

        a = IloArray<IloArray<IloNumVarArray>>(env, numClasses);

        delta = IloArray<IloNumVarArray>(env, numClasses);

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];

            a[k] = IloArray<IloNumVarArray>(env, Nk);

            delta[k] = IloNumVarArray(env, Nk);

            int ni = (int)classes[k].itemIndices.size();

            for (int s = 0; s < Nk; s++) {

                a[k][s] = IloNumVarArray(env, ni);

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    std::ostringstream nm;

                    nm << "a_" << k << "_" << s << "_" << i;

                    a[k][s][i] = IloNumVar(
                        env,
                        0,
                        items[idx].demand,
                        ILOINT, // (17)
                        nm.str().c_str()
                    );
                }

                std::ostringstream dn;

                dn << "d_" << k << "_" << s;

                delta[k][s] = IloNumVar(
                    env,
                    0,
                    1,
                    ILOBOOL, // (18)
                    dn.str().c_str()
                );
            }
        }

        // ==================================================
        // OBJECTIVE (13)
        // ==================================================

        IloExpr obj(env);

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            for (int s = 0; s < Nk; s++) {

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    obj += items[idx].value * a[k][s][i];
                }

                obj -= classes[k].cost * delta[k][s];
            }
        }

        model.add(IloMaximize(env, obj));

        obj.end();

        // ==================================================
        // CONSTRAINT 14
        // ==================================================

        IloExpr cap(env);

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            for (int s = 0; s < Nk; s++) {

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    cap += items[idx].length * a[k][s][i];
                }

                cap += classes[k].fixedLoss * delta[k][s];
            }
        }

        model.add(cap <= knapsackCapacity);

        cap.end();

        // ==================================================
        // CONSTRAINT 15
        // ==================================================

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            for (int i = 0; i < ni; i++) {

                int idx = classes[k].itemIndices[i];

                IloExpr dem(env);

                for (int s = 0; s < Nk; s++) {
                    dem += a[k][s][i];
                }

                model.add(dem <= items[idx].demand);

                dem.end();
            }
        }

        // ==================================================
        // CONSTRAINT 16
        // ==================================================

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            for (int s = 0; s < Nk; s++) {

                IloExpr len(env);

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    len += items[idx].length * a[k][s][i];
                }

                len += classes[k].fixedLoss * delta[k][s];

                model.add(
                    delta[k][s] * classes[k].minCapacity <= len
                );

                model.add(
                    len <= delta[k][s] * classes[k].maxCapacity
                );

                len.end();
            }
        }

        std::cout << "Model built successfully.\n";
    }

    // ==================================================
    // SOLVE
    // ==================================================

    bool solve(double timeLimit) {

        try {

            cplex.setParam(
                IloCplex::Param::TimeLimit,
                timeLimit
            );

            cplex.setParam(
                IloCplex::Param::Threads,
                4
            );

            cplex.setParam(
                IloCplex::Param::MIP::Display,
                2
            );

            std::cout << "\nSolving...\n";

            if (!cplex.solve()) {

                std::cout
                    << "No feasible solution.\n";

                return false;
            }

            return true;
        }
        catch (IloException& e) {

            std::cerr
                << "CPLEX exception: "
                << e
                << "\n";

            return false;
        }
    }

    // ==================================================
    // PRINT SOLUTION
    // ==================================================

    void printSolution() {

        std::cout << "\n========== SOLUTION ==========\n";

        std::cout
            << "Status    : "
            << cplex.getStatus()
            << "\n";

        std::cout
            << "Objective : "
            << cplex.getObjValue()
            << "\n";

        std::cout
            << "Gap       : "
            << cplex.getMIPRelativeGap() * 100.0
            << "%\n";

        double totalUsed = 0.0;
        int totalComp = 0;

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            std::cout
                << "\nClass "
                << classes[k].id
                << ":\n";

            for (int s = 0; s < Nk; s++) {

                if (cplex.getValue(delta[k][s]) < 0.5)
                    continue;

                totalComp++;

                std::cout
                    << "  Compartment "
                    << s
                    << "\n";

                double cLen = classes[k].fixedLoss;

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    double cnt =
                        cplex.getValue(a[k][s][i]);

                    if (cnt < 0.5)
                        continue;

                    std::cout
                        << "    Item "
                        << items[idx].id
                        << " -> "
                        << cnt
                        << "\n";

                    cLen += cnt * items[idx].length;
                }

                totalUsed += cLen;

                std::cout
                    << "    Total length = "
                    << cLen
                    << "\n";
            }
        }

        std::cout
            << "\nUsed capacity = "
            << totalUsed
            << " / "
            << knapsackCapacity
            << "\n";

        std::cout
            << "Opened compartments = "
            << totalComp
            << "\n";
    }

    // ==================================================
    // EXPORT CSV
    // ==================================================

    void exportSolution(const std::string& filename) {

        std::ofstream out(filename);

        out << "class,compartment,item,count\n";

        for (int k = 0; k < numClasses; k++) {

            int Nk = maxCompartments[k];
            int ni = (int)classes[k].itemIndices.size();

            for (int s = 0; s < Nk; s++) {

                if (cplex.getValue(delta[k][s]) < 0.5)
                    continue;

                for (int i = 0; i < ni; i++) {

                    int idx = classes[k].itemIndices[i];

                    double cnt =
                        cplex.getValue(a[k][s][i]);

                    if (cnt < 0.5)
                        continue;

                    out
                        << classes[k].id << ","
                        << s << ","
                        << items[idx].id << ","
                        << cnt << "\n";
                }
            }
        }

        out.close();

        std::cout
            << "Solution exported to "
            << filename
            << "\n";
    }
};

// ======================================================
// MAIN
// ======================================================

int main() {

    try {

        std::cout
            << "Current working directory:\n"
            << std::filesystem::current_path().string()
            << "\n\n";

        // ==================================================
        // DATASET SELECTION
        // ==================================================

        std::string dataset;

        std::cout
            << "Dataset size (s/m/l): ";

        std::cin >> dataset;

        std::string classesFile;
        std::string itemsFile;

        if (dataset == "s") {

            classesFile = "c_s.csv";
            itemsFile = "i_s.csv";
        }
        else if (dataset == "m") {

            classesFile = "c_m.csv";
            itemsFile = "i_m.csv";
        }
        else if (dataset == "l") {

            classesFile = "c_l.csv";
            itemsFile = "i_l.csv";
        }
        else {

            std::cerr
                << "Invalid dataset.\n";

            return 1;
        }

        // ==================================================
        // USER INPUTS
        // ==================================================

        double knapsackCapacity;

        std::cout
            << "Knapsack capacity: ";

        std::cin >> knapsackCapacity;

        double timeLimit;

        std::cout
            << "Time limit (s): ";

        std::cin >> timeLimit;

        // ==================================================
        // INFO
        // ==================================================

        std::cout
            << "\n=== Constrained Compartmentalized Knapsack Solver ===\n";

        std::cout
            << "Dataset    : " << dataset << "\n";

        std::cout
            << "Capacity   : " << knapsackCapacity << "\n";

        std::cout
            << "Classes    : " << classesFile << "\n";

        std::cout
            << "Items      : " << itemsFile << "\n";

        std::cout
            << "Time limit : " << timeLimit << " s\n";

        // ==================================================
        // LOAD DATA
        // ==================================================

        auto classes =
            loadClasses(classesFile);

        auto items =
            loadItems(itemsFile);

        // ==================================================
        // SOLVER
        // ==================================================

        CompartmentalizedKnapsack solver(
            knapsackCapacity,
            std::move(items),
            std::move(classes)
        );

        solver.buildModel();

        // ==================================================
        // SOLVE
        // ==================================================

        if (solver.solve(timeLimit)) {

            solver.printSolution();

            solver.exportSolution(
                dataset + "_solution.csv"
            );
        }
        else {

            std::cerr
                << "Failed to solve.\n";
        }

        return 0;
    }
    catch (const std::exception& e) {

        std::cerr
            << "Error: "
            << e.what()
            << "\n";

        return 1;
    }
    catch (IloException& e) {

        std::cerr
            << "CPLEX error: "
            << e
            << "\n";

        return 1;
    }
}
