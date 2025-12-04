import numpy as np
from atomic_number import atomic_number

class Molecule:
    """Describes characteristics of molecules input as .xyz files and various functions which can be performed upon them"""

    def __init__ (self, xyz_file):
        """Initialises the molecule class by reading the .xyz file and storing the infomation as self"""#should contain info on xyzfile format etc 

        # opens xyz file, reads line by line and retrieves the indexed zero line which contains the number of atoms in the xyz file 
        with open(xyz_file,'r') as file: 
            self.file = file.readlines()  # dont call this self.file - its just the lines of the file
        self.natoms = int(self.file[0])   

        # opens the xyz file, ignores the first two lines, for each line builds a dictionary containing the atomic symbol and cartesian coordinates
        self.xyz_list = [] 

        # for line in self.file_lines[2:]: eds way 
        with open(xyz_file, 'r') as file:   

            file.readline()
            file.readline()

            #for loop to build dictionary for each line, adds atomic symbol to dictionary and coordinates to list 
            for line in file:   
                atom_dict={}  
                coords = []  
                for i in line.split():  
                    try:
                        coords.append(float(i)) 
                    except ValueError:
                        atom_dict.update({"element":i}) 

                #puts elements together to make tuple of dictionaries containing coordinates as numpy arrays
                array = np.array(coords)                 
                atom_dict.update({"coordinates":array})  
                self.xyz_list.append(atom_dict)   
        exit
        self.xyz = tuple(self.xyz_list) 

    def rawCM(self):
        """Returns a coloumb matrix for the molecule in the form of a numpy array"""

        table = [] 
       
        # for loop to populate coloumb matrix by row with conditional statement to deal with i==j
        for j in range(len(self.xyz)): 
            row = []
            for i in range (len(self.xyz)):
                if j == i:  
                    Zi = atomic_number[(self.xyz[i])["element"]] 
                    row.append(0.5*Zi**2.4)
                else:
                    Zi = atomic_number[(self.xyz[j])["element"]]
                    Zj = atomic_number[(self.xyz[i])["element"]]
                    Ri = ((self.xyz[j])["coordinates"])
                    Rj = ((self.xyz[i])["coordinates"])
                    row.append((Zi*Zj)/np.linalg.norm(Ri-Rj))

            table.append(row)
        array = np.array(table)
        return array

    def eigenCM(self):
        """Returns the eigenvalues of the coulomb matrix calculated by rawCM() as a numpy array, and sorts them in decreasing size"""
        matrix = self.rawCM()
        eigval, evect = np.linalg.eig(matrix)
        eigval_array = np.array(eigval) #redundant
        eigval_sorted_array = np.sort(eigval_array)[::-1]  
        return eigval_sorted_array

    def eigenCM_distance(self, mol2):
        """Returns the distance between the self molecule and another molecule input as an argument.
        If the two molecules eigenvalue lengths are not equivalent, the shorter eigenvalue has n '0' elements added to match"""

        # conditional statement assesses which (if any) eigenvalue length needs zero elements addded, works out how many and then adds using for loop
        # would be better to assign variables here instead of in each function and also bring dist calc to end of function instead

        if len(self.xyz) == len(mol2.xyz):
            dist = np.linalg.norm((self.eigenCM())-(mol2.eigenCM()))  
            return dist 
        elif len(self.xyz) < len(mol2.xyz):   
            x = len(mol2.xyz)-len(self.xyz)  
            self_eig = self.eigenCM() 
            mol2_eig = mol2.eigenCM() 
            for i in range(x):    #should be a numpy way to do this
                self_eig = np.append(self_eig, 0) 
            dist = np.linalg.norm(self_eig-mol2_eig)
            return dist
        #lots of shared logic here - best way should be more readable 
        elif len(mol2.xyz) < len(self.xyz):
            x = len(self.xyz) - len(mol2.xyz)
            self_eig = self.eigenCM() 
            mol2_eig = mol2.eigenCM()
            for i in range(x):
                mol2_eig = np.append(mol2_eig, 0)
            dist = np.linalg.norm(self_eig-mol2_eig)
            return dist
        
    def sortedCM(self):
        """Returns a sorted coloumb matrix with the atoms sorted into descending order of each rows euclidean norm"""

        rawCM = self.rawCM()

        #loops through tuple of dictionaries calculating norm values from rawCM and adding a new 'norm' value to each atoms dictionary

        for i in range(len(self.xyz)):  
            atom_dict = self.xyz[i]
            norm = np.linalg.norm(rawCM[i])
            atom_dict.update({"norm":norm})

        #sorts into decreasing order
        self_list = list(self.xyz)   
        self_sorted_list = sorted(self_list, key = lambda x: x['norm'], reverse=True) 
        self_sorted = tuple(self_sorted_list)
    
        #builds coloumb matrix from ordered molecule information 
        #this should call the previous function, or worst case create a new function of that logic 
        table = [] 
        for j in range(len(self_sorted)): 
            row = []
            for i in range (len(self_sorted)):
                if j == i:  
                    Zi = atomic_number[(self_sorted[i])["element"]] 
                    row.append(0.5*Zi**2.4)
                else:
                    Zi = atomic_number[(self_sorted[j])["element"]]
                    Zj = atomic_number[(self_sorted[i])["element"]]
                    Ri = ((self_sorted[j])["coordinates"])
                    Rj = ((self_sorted[i])["coordinates"])
                    row.append((Zi*Zj)/np.linalg.norm(Ri-Rj))

            table.append(row)
        array = np.array(table)
        return array
    
    def sortedCM_distance(self, molecule):
        """Recieves another molecule as an argument and returns the distance between the self molecule and argument molecule defined 
        as the Frobenius norm of the matrix difference between the sorted coloumb matrices of the two molecules."""
        #may be better to use numpy.pad() here - tip go through the numpy docs

        #generates sorted coloumb matrices 
        self_matrix = self.sortedCM()
        molecule_matrix = molecule.sortedCM()

        #returns norm of vector difference between two molecules if both contain same no. of atoms
        if len(self.xyz) == len(molecule.xyz):
            matrix_difference = np.subtract(self_matrix, molecule_matrix)
            return np.linalg.norm(matrix_difference)
        
        #if self contains less atoms than molecule this pads self with zeros to allow norm calculation
        elif len(self.xyz) < len(molecule.xyz):
            x = len(molecule.xyz) - len(self.xyz)
            #makes an array of zeros to bring no. of columns to correct length, then appends to array
            matrix_padding = np.zeros((len(self.xyz),x))
            self_matrix = np.append(self_matrix,matrix_padding,axis=1)
            #makes and array of zeros to bring no. of columns to correct length and appends to array
            matrix_padding2 = np.zeros((x,(len(self.xyz)+x)))
            self_matrix = np.append(self_matrix, matrix_padding2, axis=0)
            matrix_difference = np.subtract(self_matrix, molecule_matrix)
            return np.linalg.norm(matrix_difference)
        
        #if molecule contains less atoms than self, molecule is padded with zeros to allow norm calculation
        elif len(self.xyz) > len(molecule.xyz):
            x = len(self.xyz) - len(molecule.xyz)
            matrix_padding = np.zeros((len(molecule.xyz),x))
            molecule_matrix = np.append(molecule_matrix,matrix_padding,axis=1)
            matrix_padding2 = np.zeros((x,(len(molecule.xyz)+x)))
            molecule_matrix = np.append(molecule_matrix, matrix_padding2, axis=0)
            matrix_difference = np.subtract(self_matrix, molecule_matrix)
            return np.linalg.norm(matrix_difference)
