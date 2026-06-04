The code was designed to operate with data from the FABIO database (v.2).

Coverage:
- 187 regions (186 countries + 1 RoW)
- 119 processes (in the mr_sup and mr_use tables)
- 123 commodities (raw and processed agricultural and food products)
- Years 2010-2021

Contact martin.bruckner@wu.ac.at for more information and access to the database.
All R codes and auxilliary data are available on GitHub: https://github.com/fineprint-global/fabio

------------
How to cite:
------------
To cite FABIO please refer to this paper:
Bruckner, M., Wood, R., Moran, D., Kuschnig, N., Wieland, H., Maus, V., Börner, J. 2019. FABIO – The Construction of the Food and Agriculture Input–Output Model. Environmental Science & Technology 53(19), 11302–11312. DOI: 10.1021/acs.est.9b03554

----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

To run the code, you will need to store the following datasets in this folder:

- E: environmental extensions for each of the 23616 commodities
    - E_2015.csv
    - E_2016.csv
    - E_2017.csv
    - E_2020.csv
    - E_2021.csv
    - E_2022.csv

- L: the Leontief inverse (based on value)
    - L_value_2015.mtx
    - L_value_2016.mtx
    - L_value_2017.mtx
    - L_value_2020.mtx
    - L_value_2021.mtx
    - L_value_2022.mtx

- Y: the final demand matrix
    - Y_2015.mtx
    - Y_2016.mtx
    - Y_2017.mtx
    - Y_2020.mtx
    - Y_2021.mtx
    - Y_2022.mtx

- X: the total output vector of all commodities
    - X.csv